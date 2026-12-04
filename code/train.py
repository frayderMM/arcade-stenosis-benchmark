"""Fase 1 (E1/E1b): segmentación de estenosis con U-Net + Weighted BCE + Dice.

- El aumento de datos se aplica a 512 en GPU y después se reduce a la resolución de entrada,
  así todas las resoluciones ven exactamente las mismas transformaciones.
- La evaluación principal es siempre a 512x512 contra la máscara original (la predicción se reescala);
  también se reporta la evaluación a la resolución nativa (comparable con Iman et al., 128x128).
- Sin selección de checkpoint: se reporta el último epoch (scheduler coseno), para que val no quede sesgada.
- E1b añade: encoder ResNet34 preentrenado (--arch r34), canales extra (--channels ch3), volteo horizontal
  (--hflip), EMA de pesos (--ema) y evaluación con el post-proceso fijado en E1 (umbral 0.4, área mínima 300 px).

Uso: python train.py --res 128 --seed 0
     python train.py --res 512 --arch r34 --ema --pos_weight 3 --hflip --channels ch3 --tag E1b_...
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from channels import N_CHANNELS, N_INTENSITY, build
from metrics import evaluate, lesion_size_cuts, postprocess

ROOT = Path(__file__).resolve().parents[1]
# Rutas configurables por variables de entorno (Kaggle); por defecto, el entorno local.
WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
DATA = Path(os.environ.get("PAPER03_DATA", WORK / "data" / "stenosis"))
RESULTS = Path(os.environ.get("PAPER03_RESULTS", ROOT / "results"))
DUPLICATES = Path(os.environ.get("PAPER03_DUPLICATES", ROOT / "results" / "val_duplicates.json"))
# Etiquetas limpias de train/val (code/clean_data.py); el test siempre sale de DATA, con las etiquetas originales.
CLEAN_DATA = Path(os.environ.get("PAPER03_CLEAN_DATA", WORK / "data" / "stenosis_clean"))
EXCLUDE = Path(os.environ.get("PAPER03_EXCLUDE", ROOT / "results" / "data_cleaning" / "exclude.json"))
POST_THR, POST_MIN_AREA = 0.4, 300  # fijados en val con los modelos E1 (results/E1_val_postproc.json)


# ---------------------------------------------------------------- modelo
class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net clásica (Ronneberger et al.), 4 niveles de downsampling."""

    def __init__(self, base=32, cin=1):
        super().__init__()
        ch = [base * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([Block(cin, ch[0])] + [Block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


SMP_UNET = {"r34": "resnet34", "convnext_t": "tu-convnext_tiny", "effb4": "efficientnet-b4", "effb5": "efficientnet-b5"}
ARCHS = ["unet", *SMP_UNET, "segformer_b2", "segformer_b3", "swinunetr", "mednext_b", "dscnet", "frunet", "csnet"]


def make_model(arch, cin, base=32):
    """Todas las redes devuelven logits (B,1,H,W). Encoders preentrenados en ImageNet: SMP_UNET y SegFormer;
    el resto se entrena desde cero, como en sus artículos originales."""
    if arch == "unet":
        return UNet(base, cin)
    if arch in SMP_UNET or arch.startswith("segformer"):
        import segmentation_models_pytorch as smp
        if arch in SMP_UNET:
            return smp.Unet(SMP_UNET[arch], encoder_weights="imagenet", in_channels=cin, classes=1)
        return smp.Segformer(f"mit_{arch[-2:]}", encoder_weights="imagenet", in_channels=cin, classes=1)
    if arch == "swinunetr":
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(in_channels=cin, out_channels=1, feature_size=48, spatial_dims=2)
    if arch == "mednext_b":
        from monai.networks.nets.mednext import create_mednext
        return create_mednext("B", spatial_dims=2, in_channels=cin, out_channels=1, kernel_size=3)
    if arch == "dscnet":
        from vendor_dscnet import DSCNet_pro
        return DSCNet_pro(cin, 1, kernel_size=9, extend_scope=1.0, if_offset=True, device="cuda", number=16, dim=1)
    if arch == "frunet":
        from vendor_frunet import FR_UNet
        return FR_UNet(num_classes=1, num_channels=cin)
    if arch == "csnet":
        from vendor_csnet import CSNet
        return CSNet(classes=1, channels=cin)
    raise ValueError(arch)


# ---------------------------------------------------------------- datos
def load(split, drop=(), channels=None, clean=False):
    """Devuelve imágenes (N,H,W) o, con channels, (N,C,H,W); los canales se calculan sobre el split completo.
    clean=True usa las máscaras corregidas de CLEAN_DATA (solo train/val; las imágenes son idénticas)."""
    base = CLEAN_DATA if clean and split != "test" else DATA
    imgs, masks = np.load(base / split / "images.npy"), np.load(base / split / "masks.npy")
    ids = json.loads((base / split / "ids.json").read_text())
    if channels is not None:
        imgs = build(imgs, channels, WORK / "cache" / f"{split}_{channels}.npy")
    keep = [i for i, n in enumerate(ids) if n not in drop]
    return imgs[keep], masks[keep], [ids[i] for i in keep]


def normalize(x):
    m, s = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True)
    return (x - m) / (s + 1e-6)


def augment(x, y, g, n_int=1, hflip=False):
    """x: (B,C,512,512), y: (B,1,512,512) float en GPU.
    Afín (rot ±15°, escala 0.9–1.1, traslación ±5%) a todos los canales; brillo/contraste/gamma solo a los
    n_int primeros (canales de imagen); volteo horizontal opcional."""
    b, dev = x.shape[0], x.device
    ang = (torch.rand(b, generator=g, device=dev) * 2 - 1) * math.radians(15)
    sc = 1 + (torch.rand(b, generator=g, device=dev) * 2 - 1) * 0.1
    tr = (torch.rand(b, 2, generator=g, device=dev) * 2 - 1) * 0.1
    fl = torch.where(torch.rand(b, generator=g, device=dev) < 0.5, -1.0, 1.0) if hflip else torch.ones(b, device=dev)
    theta = torch.stack([torch.stack([fl * torch.cos(ang) / sc, -torch.sin(ang) / sc, tr[:, 0]], 1),
                         torch.stack([fl * torch.sin(ang) / sc, torch.cos(ang) / sc, tr[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()
    gamma = torch.exp((torch.rand(b, 1, 1, 1, generator=g, device=dev) * 2 - 1) * 0.2)
    c = 1 + (torch.rand(b, 1, 1, 1, generator=g, device=dev) * 2 - 1) * 0.1
    br = (torch.rand(b, 1, 1, 1, generator=g, device=dev) * 2 - 1) * 0.1
    xi = ((x[:, :n_int].clamp(0, 1) ** gamma) * c + br).clamp(0, 1)
    return torch.cat([xi, x[:, n_int:]], 1), y


def to_res(x, y, res):
    if res == 512:
        return x, y
    return F.interpolate(x, size=res, mode="area"), (F.interpolate(y, size=res, mode="area") > 0.5).float()


def random_crop(x, y, size, g):
    """Recorte aleatorio independiente por imagen (x, y: (B,C,H,W))."""
    b, _, h, w = x.shape
    oy = torch.randint(0, h - size + 1, (b,), generator=g, device=x.device).tolist()
    ox = torch.randint(0, w - size + 1, (b,), generator=g, device=x.device).tolist()
    return (torch.stack([x[i, :, oy[i]:oy[i] + size, ox[i]:ox[i] + size] for i in range(b)]),
            torch.stack([y[i, :, oy[i]:oy[i] + size, ox[i]:ox[i] + size] for i in range(b)]))


# ---------------------------------------------------------------- pérdida
def wce_dice(logits, y, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


# ---------------------------------------------------------------- inferencia
@torch.no_grad()
def predict_proba(model, imgs, res, dev, bs=8):
    """imgs: (N,C,512,512) uint8. Devuelve probabilidades a 512 y a la resolución nativa (float16)."""
    model.eval()
    p512, pnat = [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs]).to(dev).float() / 255
        xr = F.interpolate(x, size=res, mode="area") if res != 512 else x
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(normalize(xr).contiguous(memory_format=torch.channels_last)).float()
        pnat.append(torch.sigmoid(lg).squeeze(1).cpu().numpy().astype(np.float16))
        lg512 = F.interpolate(lg, size=512, mode="bilinear", align_corners=False) if res != 512 else lg
        p512.append(torch.sigmoid(lg512).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(p512), np.concatenate(pnat)


def predict(model, imgs, res, dev, bs=8):
    """Compatibilidad con E1: máscaras binarias (umbral 0.5) a 512 y nativa; imgs (N,H,W) o (N,C,H,W)."""
    if imgs.ndim == 3:
        imgs = imgs[:, None]
    p512, pnat = predict_proba(model, imgs, res, dev, bs)
    return p512 > 0.5, pnat > 0.5


def downsample_masks(masks, res):
    if res == 512:
        return masks
    t = torch.from_numpy(masks).float().unsqueeze(1)
    return (F.interpolate(t, size=res, mode="area") > 0.5).squeeze(1).numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--arch", default="unet", choices=ARCHS)
    ap.add_argument("--channels", default="raw", choices=["raw", "ch3"])
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--crop", type=int, default=0, help="entrenar con recortes aleatorios de este tamaño (0 = imagen completa); la inferencia siempre es sobre la imagen completa")
    ap.add_argument("--tag", default="E1_unet")
    ap.add_argument("--folds", default="", help="E3: folds.json de make_folds.py; entrena con train+val salvo --fold y evalúa en --fold")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--pseudo", default="", help="E3b: pseudo_labels.npz de make_pseudo.py; añade al entrenamiento las imágenes de syntax del fold")
    ap.add_argument("--samples", type=int, default=0, help="presupuesto de muestras; si > 0, epochs = round(samples / n_train) (mismo presupuesto con más datos)")
    ap.add_argument("--clean", action="store_true", help="etiquetas limpias (clean_data.py) y exclusión de results/data_cleaning/exclude.json en train")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    out = RESULTS / "runs" / f"{a.tag}_r{a.res}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    dup = {d["val"] for d in json.loads(DUPLICATES.read_text())}
    if a.folds:  # E3: CV agrupado sobre train+val; las exclusiones van implícitas en folds.json
        fmap = json.loads(Path(a.folds).read_text())["folds"]
        xs, ys, ks = [], [], []
        for s in ("train", "val"):
            x_, y_, ids_ = load(s, channels=a.channels, clean=a.clean)
            xs.append(x_), ys.append(y_), ks.extend(f"{s}/{n}" for n in ids_)
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        fold = np.array([fmap.get(k, -1) for k in ks])
        tr_i, va_i = np.flatnonzero((fold >= 0) & (fold != a.fold)), np.flatnonzero(fold == a.fold)
        assert len(va_i) > 0, "fold vacío"
        tr_x, tr_y, va_x, va_y = xs[tr_i], ys[tr_i], xs[va_i], ys[va_i]
        va_keys = [ks[i] for i in va_i]
        del xs, ys
    else:
        excl = {k.split("/")[1] for k in json.loads(EXCLUDE.read_text()) if k.startswith("train/")} if a.clean else set()
        tr_x, tr_y, _ = load("train", drop=excl, channels=a.channels, clean=a.clean)
        va_x, va_y, _ = load("val", drop=dup, channels=a.channels, clean=a.clean)
    cuts = lesion_size_cuts(tr_y)  # cortes de tamaño solo con etiquetas reales
    n_pseudo = 0
    if a.pseudo:  # E3b: imágenes de syntax con pseudoetiquetas del profesor de ESTE fold (make_pseudo.py)
        assert a.folds and a.channels == "raw", "--pseudo requiere --folds y canales raw"
        import cv2
        z = np.load(a.pseudo)
        syn = Path(os.environ.get("PAPER03_ARCADE", ROOT / "arcade" / "arcade")) / "syntax"
        px_, py_ = [], []
        for k in (k for k in z.files if k.startswith(f"{a.fold}__")):
            _, sp, name = k.split("__")
            px_.append(cv2.imread(str(syn / sp / "images" / name), cv2.IMREAD_GRAYSCALE))
            py_.append(np.unpackbits(z[k])[: 512 * 512].reshape(512, 512))
        n_pseudo = len(px_)
        assert n_pseudo > 0, "sin pseudoetiquetas para este fold"
        tr_x = np.concatenate([tr_x, np.stack(px_)[:, None]])
        tr_y = np.concatenate([tr_y, np.stack(py_).astype(tr_y.dtype)])
        print(f"pseudoetiquetas: {n_pseudo} imágenes de syntax añadidas (train total {len(tr_x)})", flush=True)
    if a.samples:
        a.epochs = max(1, round(a.samples / len(tr_x)))
        print(f"presupuesto {a.samples} muestras -> {a.epochs} épocas sobre {len(tr_x)} imágenes", flush=True)
    n_int = N_INTENSITY[a.channels]

    X = torch.from_numpy(tr_x).to(dev)  # uint8 en GPU: (N,C,512,512)
    Y = torch.from_numpy(tr_y).to(dev)
    model = make_model(a.arch, N_CHANNELS[a.channels], a.base).to(dev).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    ema = None
    if a.ema:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    eval_model = (lambda: ema.module) if ema is not None else (lambda: model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(X) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device=dev).manual_seed(a.seed)
    pw = torch.tensor(a.pos_weight, device=dev)

    log, t0 = [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=g, device=dev)
        tot = 0.0
        for i in range(0, len(X), a.bs):
            idx = perm[i:i + a.bs]
            x, y = augment(X[idx].float() / 255, Y[idx].float().unsqueeze(1), g, n_int, a.hflip)
            x, y = to_res(x, y, a.res)
            if a.crop:
                x, y = random_crop(x, y, a.crop, g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = wce_dice(model(normalize(x).contiguous(memory_format=torch.channels_last)).float(), y, pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item() * len(idx)
        entry = {"epoch": ep, "loss": tot / len(X), "time_min": (time.time() - t0) / 60,
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        if ep % a.eval_every == 0 or ep == a.epochs:
            p512, _ = predict_proba(eval_model(), va_x, a.res, dev)
            m = evaluate(p512 > 0.5, va_y, cuts)
            mp = evaluate(postprocess(p512, POST_THR, POST_MIN_AREA), va_y)
            entry.update({"val_px_f1": m["px_f1"], "val_les_f1": m["les_f1"],
                          "val_post_px_f1": mp["px_f1"], "val_post_les_f1": mp["les_f1"]})
        log.append(entry)
        print(json.dumps(entry), flush=True)

    train_min = (time.time() - t0) / 60
    p512, pnat = predict_proba(eval_model(), va_x, a.res, dev)
    res = {"config": vars(a), "n_params": n_params, "train_min": train_min, "gpu": torch.cuda.get_device_name(),
           "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
           "n_val": len(va_x), "n_val_dropped_dup": len(dup), "n_train": len(tr_x), "n_pseudo": n_pseudo, "clean": a.clean,
           "val_at512": evaluate(p512 > 0.5, va_y, cuts),
           "val_native": evaluate(pnat > 0.5, downsample_masks(va_y, a.res)),
           "val_post": evaluate(postprocess(p512, POST_THR, POST_MIN_AREA), va_y, cuts)}
    if a.folds:  # probabilidades con TTA (volteo horizontal) para elegir post-proceso y ensamble fuera de fold
        preds = WORK / "preds"
        preds.mkdir(parents=True, exist_ok=True)
        te_x = load("test", channels=a.channels)[0]
        for split, xx, kk in (("oof", va_x, va_keys), ("test", te_x, None)):
            q = predict_proba(eval_model(), xx, a.res, dev)[0].astype(np.float32)
            q = (q + predict_proba(eval_model(), np.ascontiguousarray(xx[..., ::-1]), a.res, dev)[0][..., ::-1]) / 2
            np.save(preds / f"{out.name}_{split}.npy", np.round(q * 255).astype(np.uint8))
            if kk is not None:
                (preds / f"{out.name}_{split}_ids.json").write_text(json.dumps(kk))
            if split == "oof":
                res["oof_tta_post"] = evaluate(postprocess(q, POST_THR, POST_MIN_AREA), va_y, cuts)
        del te_x
    (WORK / "models").mkdir(parents=True, exist_ok=True)
    torch.save(eval_model().state_dict(), WORK / "models" / f"{out.name}.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("FINAL", json.dumps(res["val_at512"]))
    print("FINAL_POST", json.dumps(res["val_post"]))


if __name__ == "__main__":
    main()
