# ARCADE stenosis benchmark

Code, audited splits and results for **"Segmentation of Coronary Stenosis Using Deep Learning on X-ray Angiography Images"** (Meza Morveli, Bravo Lázaro and Ticona; Universidad ESAN).

The task is binary, pixel-level segmentation of coronary stenoses in X-ray angiography (ARCADE, `stenosis` subset), also evaluated at lesion level.

## Main results (official test set, 300 images)

| Configuration | Pixel F1 (95% CI) | Per-image F1 | Lesion F1 |
|---|---|---|---|
| Replicated published baseline (U-Net from scratch, 128 px) | 0.572 | | |
| Best single architecture, equal budget (SegFormer MiT-B3) | 0.637 (0.613–0.660) | 0.628 | 0.821 |
| Heterogeneous ensemble selected on validation | 0.648 | 0.640 | 0.806 |
| **Sequence-grouped 5-fold CV ensemble (SegFormer-B3 + U-Net ResNet34), final model** | **0.669 (0.648–0.688)** | **0.658** | **0.843** |
| Same + pseudo-labels from `syntax` (pre-registered extension; no gain) | 0.662 (0.640–0.682) | 0.651 | 0.827 |

- The five best of 15 architectures, trained under an equal budget, lie within 1.5 points (0.622–0.637), and their confidence intervals overlap.
- Protocol changes move the score by almost 10 points.
- Every use of the test set is logged in [`results/test_usage_log.md`](results/test_usage_log.md). The test set was never used to select or tune a model.

## Data

Download ARCADE from Zenodo ([record 10390295](https://zenodo.org/records/10390295), CC0 1.0) and unzip it into `arcade/`, so that the folder `arcade/arcade/stenosis/{train,val,test}` exists.

The data are not redistributed here. Our audit outputs are:

| File | Content |
|---|---|
| `results/val_duplicates.json` | Validation images that duplicate training images (the "clean validation" set excludes them) |
| `results/data_cleaning/groups.json` | Groups of frames from the same sequence (pHash ≤ 10, union-find) |
| `results/data_cleaning/folds.json` | Sequence-grouped 5-fold split of the cleaned train + val images |
| `results/data_cleaning/clean_patch*.npz` | Conservative label corrections (train/val only; test labels are untouched) |
| `results/error_analysis/near_dup_label_consistency.json` | Label conflicts between near-duplicate frames |
| `results/arcade_manifest.json` | md5 manifest used to verify the data |

## Repository layout

```
code/      data preparation, audit, cleaning, folds, training (train.py), nnU-Net/U-Mamba runner,
           ensembles and test evaluation (ensemble_e2.py, ensemble_e3.py, ensemble_e3b.py),
           bootstrap CIs (test_cis_e2.py), failure analysis, tables
kaggle/    Kaggle kernels and job queue used for training (2x T4)
results/   per-run configs and validation metrics, test metrics (JSON), logs, figures, test-usage log
docs/      protocol, lab notebook, results and error analysis (in Spanish)
```

Heavy artefacts (arrays, model weights, cached probabilities) are kept outside the repository, in `~/paper03_work/`. You can change that location with the `PAPER03_WORK` environment variable.

## Reproduce

```bash
python code/prepare_data.py                 # COCO polygons -> 512x512 masks, validation duplicates
python code/verify_data.py make             # md5 manifest
python code/audit_splits.py                 # duplicate search across splits and sequence groups
python code/clean_data.py && python code/apply_clean.py && python code/make_folds.py

# training runs on Kaggle (requires your own Kaggle token in ~/.kaggle/)
bash kaggle/push_e2.sh <user> paper03-e2-smp kaggle/configs/e2_smp.json
bash kaggle/pull.sh <user> paper03-e2-smp

# selection on validation / out-of-fold, then a single logged evaluation on test
python code/ensemble_e2.py val  && python code/ensemble_e2.py test
python code/ensemble_e3.py oof  && python code/ensemble_e3.py test
python code/ensemble_e3b.py oof && python code/ensemble_e3b.py test   # runs only if E3b wins out-of-fold
python code/test_cis_e2.py                                             # bootstrap CIs of the benchmark
```

Before evaluating on the test set, read the rules in `docs/02_protocolo.md` §5.

## Third-party code

`code/vendor_dscnet.py` (YaoleiQi/DSCNet), `code/vendor_frunet.py` (lseventeen/FR-UNet) and `code/vendor_csnet.py` (iMED-Lab/CS-Net) are adapted from their MIT-licensed repositories. nnU-Net v2 and U-Mamba are used through their own packages.
