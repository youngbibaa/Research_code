# Brain-MRI analysis system: patient-level evaluation code

Reproduces every number in the paper (`Paper/IEEE_Research_Paper.tex`). **No results are shipped:
all tables in the paper are filled from the files this code writes.**

## Data
Cheng et al., *brain tumor dataset* (Figshare, 3,064 T1-CE slices, 233 patients, 3 tumour types, masks, PID).
Download all four zip parts, extract every `*.mat` into one folder (`1.mat ... 3064.mat`).
Check the licence/terms on the dataset page and record the access date in the paper.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q tests                      # split/metric unit tests (no data needed)
python prepare_data.py --raw /path/to/mat      # cache + patient-level splits (asserts no patient overlap)
python run_experiments.py --debug              # smoke test: 1 epoch, tiny subset, writes *_DEBUG.csv only
python run_experiments.py --seeds 0 --folds 0 1 2 3 4        # first full pass (5 runs per method)
python run_experiments.py --seeds 0 1 2 --folds 0 1 2 3 4   # final: 15 runs (resumes automatically)
python analyze.py                              # tables, tests, figures/, Research_Experiments.xlsx
```
Seeds: 0, 1, 2 (split + init). Hyper-parameters are fixed a priori (see `mri/deep.py`, `run_experiments.py`)
and are **not** tuned on test folds. Early stopping / temperature scaling use validation patients only.

## What is measured
| id | method | role |
|---|---|---|
| B1 | handcrafted (intensity+GLCM+HOG) + LightGBM | classical baseline |
| B2 | ResNet-18, ImageNet init, full slice | deep baseline |
| A3 | B2 without pretraining | ablation |
| A1 | ROI crop only (predicted ROI) | ablation |
| **P** | ROI fusion: full slice + predicted-ROI crop, shared ResNet-18, temperature scaling | **proposed** |
| A2 | P with ground-truth ROI at test time | upper bound (how much error is segmentation error) |
| S0/S1/S2 | Otsu / U-Net(ResNet-34) scratch / U-Net(ResNet-34) ImageNet | segmentation module |

`raw` = softmax, `cal` = after temperature scaling (calibration ablation = raw vs cal).

## Notes for honest reporting
* The code was unit-tested (splits, metrics) and `analyze.py` was smoke-tested on synthetic numbers only;
  the deep-learning part (`mri/deep.py`, `run_experiments.py`) has **not** been run on the real data by the
  author of this template. Run `--debug` first and fix any environment issue (e.g. offline weight download).
* If pretrained weights cannot be downloaded, say so in the paper and report what was actually used.
* Report what you get, including negative results (the example paper does: graphs did not help).
