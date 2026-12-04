"""Hoja de revisión clínica a ciegas de casos ambiguos (predicciones OOF de E3a; NO usa test).

  python make_review_sheet.py

Selección (sin las imágenes ya excluidas por errores evidentes):
  1. fallos (Dice < 0.3) cuya zona anotada no es más oscura que su entorno (sin estrechamiento visible);
  2. fallos en los que ambos modelos coinciden con alta confianza fuera de la anotación (mayor confianza primero);
  3. peores imágenes de val en E2 que siguen fallando en E3a;
  4. controles: casos en los que anotación y modelo coinciden (Dice >= 0.8), para calibrar al revisor.
Para cada caso, la anotación original y la predicción del modelo se muestran como "Marca A" y "Marca B" en orden
aleatorio y equilibrado (mitad y mitad; semilla fija). La clave queda en clave_NO_ENVIAR.json, que no se comparte con el revisor.
Salida: results/revision_clinica/{revision_estenosis.html, clave_NO_ENVIAR.json}
"""
import base64
import csv
import json

import cv2
import numpy as np

from ensemble_e3 import FOLDS, labels, oof_probs
from metrics import postprocess
from train import RESULTS, load

OUT = RESULTS / "revision_clinica"
EA = RESULTS / "error_analysis"
N_CONF, N_CONTROL, SEED = 14, 4, 0
COL = {"A": (0, 200, 255), "B": (255, 200, 0)}  # cian y amarillo (RGB)


def jpg(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def marked(img, m, letter):
    rgb = np.dstack([img] * 3).copy()
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cs, -1, COL[letter], 2)
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        cv2.putText(rgb, letter, (min(x + w + 3, 495), max(y + 12, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[letter], 2)
    return rgb


def select():
    rows = {r["id"]: r for r in csv.DictReader(open(EA / "caract_per_image.csv", encoding="utf-8"))}
    f = lambda r, k: float(r[k])
    excluded = set(json.loads((RESULTS / "data_cleaning" / "exclude.json").read_text()))
    fails = [r for r in rows.values() if f(r, "dice") < 0.3 and r["id"] not in excluded and f(r, "n_lesions") > 0]
    sel, why = [], {}

    def add(ids, reason):
        for k in ids:
            if k not in sel:
                sel.append(k)
                why[k] = reason
    add([r["id"] for r in fails if f(r, "min_lesion_contrast") < 0], "zona anotada sin estrechamiento visible")
    conf = sorted([r for r in fails if f(r, "p_max_outside_gt") > 0.8 and f(r, "model_agreement") >= 0.5],
                  key=lambda r: -f(r, "p_max_outside_gt"))
    add([r["id"] for r in conf if r["id"] not in sel][:N_CONF], "ambos modelos señalan con alta confianza otra zona")
    e3 = json.loads((EA / "resumen_e3a_oof.json").read_text(encoding="utf-8"))["e2_worst_val_now"]
    add([k for k, d in e3.items() if d < 0.4 and k not in excluded], "falla con todos los modelos (val, E2 y E3a)")
    rng = np.random.default_rng(SEED)
    good = sorted(k for k, r in rows.items() if f(r, "dice") >= 0.8 and f(r, "n_lesions") > 0 and k not in excluded)
    add(list(rng.choice(good, N_CONTROL, replace=False)), "control (anotación y modelo coinciden)")
    return sel, why


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sel, why = select()
    oof = json.loads((RESULTS / "E3a_oof.json").read_text(encoding="utf-8"))
    ch = oof["chosen"]
    thr, area = oof[ch]["best_cfg"]
    keys = sorted(json.loads(FOLDS.read_text())["folds"])
    idx = [keys.index(k) for k in sel]
    ya = labels(False)
    pred = postprocess(np.mean([oof_probs(x, keys) for x in oof[ch]["runs"]], 0)[idx], thr, area)
    imgs = {}
    for s in ("train", "val"):
        x, _, ids = load(s)
        imgs.update({f"{s}/{n}": im for n, im in zip(ids, x)})

    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(sel))  # los controles quedan mezclados con el resto
    gt_a = rng.permutation(np.arange(len(sel)) < (len(sel) + 1) // 2)  # mitad de casos con la anotación como A
    cases, key = [], {}
    for j, i in enumerate(order):
        k = sel[i]
        code = f"C{j + 1:02d}"
        gt_is_a = bool(gt_a[j])
        ma, mb = (ya[k], pred[i]) if gt_is_a else (pred[i], ya[k])
        img = imgs[k]
        cases.append({"code": code, "img": jpg(np.dstack([img] * 3)), "a": jpg(marked(img, ma, "A")), "b": jpg(marked(img, mb, "B"))})
        key[code] = {"imagen": k, "marca_A": "anotación original" if gt_is_a else "modelo E3a",
                     "marca_B": "modelo E3a" if gt_is_a else "anotación original", "motivo_selección": why[k]}
    (OUT / "clave_NO_ENVIAR.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "revision_estenosis.html").write_text(html(cases), encoding="utf-8")
    print(f"{len(cases)} casos ->", OUT)
    print({r: sum(v["motivo_selección"] == r for v in key.values()) for r in set(why.values())})


def html(cases):
    q = lambda name, opts: "".join(
        f'<label><input type="radio" name="{name}" value="{o}"> {o}</label>' for o in opts)
    blocks = []
    for c in cases:
        k = c["code"]
        blocks.append(f"""
<section class="case" id="{k}">
  <h2>Caso {k}</h2>
  <div class="imgs">
    <figure><img src="{c['img']}" alt="{k} sin marcas"><figcaption>Sin marcas</figcaption></figure>
    <figure><img src="{c['a']}" alt="{k} marca A"><figcaption>Marca A (cian)</figcaption></figure>
    <figure><img src="{c['b']}" alt="{k} marca B"><figcaption>Marca B (amarillo)</figcaption></figure>
  </div>
  <div class="qs">
    <p><b>1.</b> ¿La <b>marca A</b> señala una estenosis significativa (≥ 50 %)?<br>{q(k + '_A', ['Sí', 'No', 'Dudoso'])}</p>
    <p><b>2.</b> ¿La <b>marca B</b> señala una estenosis significativa (≥ 50 %)?<br>{q(k + '_B', ['Sí', 'No', 'Dudoso'])}</p>
    <p><b>3.</b> ¿Hay alguna estenosis significativa que <b>ninguna</b> marca señale?<br>{q(k + '_otra', ['Sí', 'No', 'Dudoso'])}</p>
    <p><b>4.</b> ¿La calidad de la imagen permite evaluarla?<br>{q(k + '_calidad', ['Sí', 'No'])}</p>
    <p><b>Comentario</b> (opcional)<br><textarea name="{k}_comentario" rows="2"></textarea></p>
  </div>
</section>""")
    codes = json.dumps([c["code"] for c in cases])
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Revisión de estenosis coronarias</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1180px;margin:0 auto;padding:16px;color:#1d1d1f;background:#fafafa}}
header{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px 18px;margin-bottom:16px}}
.case{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 18px;margin:14px 0}}
.case.done{{border-left:6px solid #2e7d32}}
.imgs{{display:flex;gap:10px;flex-wrap:wrap}} figure{{margin:0;flex:1;min-width:300px}}
figure img{{width:100%;border-radius:4px;cursor:zoom-in;background:#000}} figcaption{{font-size:13px;color:#555;text-align:center}}
.zoom{{position:fixed;inset:0;background:rgba(0,0,0,.9);display:flex;align-items:center;justify-content:center;z-index:9}}
.zoom img{{max-width:96vw;max-height:96vh}}
.qs p{{margin:8px 0}} label{{margin-right:16px;white-space:nowrap}} textarea{{width:100%}}
#bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;z-index:5;display:flex;gap:12px;align-items:center}}
button{{padding:8px 14px;font-size:15px;cursor:pointer}}
</style></head><body>
<header>
<h1>Revisión de estenosis coronarias en angiografía</h1>
<p>Gracias por su ayuda. Cada caso muestra una angiografía coronaria sin marcas y la misma imagen con dos marcas
(<b>A</b> y <b>B</b>). Cada marca señala zonas que <i>alguien</i> considera estenosis; no se indica el origen de cada marca.
Para cada caso, responda si cada marca señala una estenosis significativa (≥ 50 %), si falta alguna estenosis
significativa sin marcar y si la calidad de la imagen permite evaluarla. Si una imagen no muestra ninguna marca, responda
<b>No</b> a esa pregunta. Haga clic en una imagen para ampliarla.</p>
<p>Las respuestas se guardan en este navegador mientras trabaja. Al terminar, pulse <b>Descargar respuestas</b> y envíe el
archivo CSV. Son {len(cases)} casos (unos 15–20 minutos).</p>
<p><label>Nombre o iniciales del revisor: <input id="revisor" size="30"></label></p>
</header>
<div id="bar"><button onclick="descargar()">Descargar respuestas (CSV)</button><span id="prog"></span></div>
{''.join(blocks)}
<script>
const CODES = {codes};
const KEY = 'revision_estenosis_v1';
const FIELDS = ['A','B','otra','calidad','comentario'];
function estado(){{const s={{revisor:document.getElementById('revisor').value}};
  document.querySelectorAll('input[type=radio]:checked, textarea').forEach(e=>{{s[e.name]=e.value}});return s}}
function guardar(){{localStorage.setItem(KEY, JSON.stringify(estado()));progreso()}}
function cargar(){{const s=JSON.parse(localStorage.getItem(KEY)||'{{}}');
  if(s.revisor) document.getElementById('revisor').value=s.revisor;
  for(const [n,v] of Object.entries(s)){{document.querySelectorAll(`[name="${{n}}"]`).forEach(e=>{{
    if(e.type==='radio') e.checked=(e.value===v); else if(e.tagName==='TEXTAREA') e.value=v;}})}}progreso()}}
function progreso(){{let n=0;CODES.forEach(c=>{{const ok=['A','B','otra','calidad'].every(f=>document.querySelector(`[name="${{c}}_${{f}}"]:checked`));
  document.getElementById(c).classList.toggle('done',ok);n+=ok}});document.getElementById('prog').textContent=`${{n}} de ${{CODES.length}} casos completos`}}
function descargar(){{const s=estado();const esc=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
  const lines=[['revisor','caso',...FIELDS].join(',')];
  CODES.forEach(c=>lines.push([esc(s.revisor),c,...FIELDS.map(f=>esc(s[c+'_'+f]))].join(',')));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{{type:'text/csv'}}));
  a.download='respuestas_revision_'+(s.revisor||'revisor').replace(/\\W+/g,'_')+'.csv';a.click()}}
document.addEventListener('change',guardar);document.addEventListener('input',guardar);
document.querySelectorAll('figure img').forEach(i=>i.onclick=()=>{{const z=document.createElement('div');z.className='zoom';
  z.innerHTML=`<img src="${{i.src}}">`;z.onclick=()=>z.remove();document.body.appendChild(z)}});
cargar();
</script></body></html>"""


if __name__ == "__main__":
    main()
