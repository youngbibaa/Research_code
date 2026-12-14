"""Step 2: run all experiments (baselines, proposed system, ablations).

Every (seed, fold) is independent and results are appended to results/metrics_long.csv,
so the script can be stopped and resumed.   Smoke test:  python run_experiments.py --debug
Full run:  python run_experiments.py --seeds 0 1 2 --folds 0 1 2 3 4
"""
import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from mri import deep as D
from mri import metrics as M
from mri.data import make_splits
from mri.features import handcrafted_all, handcrafted_one

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--seg-epochs", type=int, default=40)
ap.add_argument("--cls-epochs", type=int, default=30)
ap.add_argument("--debug", action="store_true", help="tiny subset, 1 epoch: checks the code only")
args = ap.parse_args()
if args.debug:
    args.seg_epochs = args.cls_epochs = 1

cache, out = Path(args.cache), Path(args.out)
(out / "preds").mkdir(parents=True, exist_ok=True)
csv_path = out / ("metrics_long_DEBUG.csv" if args.debug else "metrics_long.csv")

meta = pd.read_csv(cache / "meta.csv")
data = D.Data(np.load(cache / "x512.npy"), np.load(cache / "m512.npy"), meta["label"].values)
y_all = meta["label"].values
splits = make_splits(meta, seeds=args.seeds)
feat_path = cache / "handcrafted.npy"
if not feat_path.exists():
    np.save(feat_path, handcrafted_all(data.x512.numpy()))
FEATS = np.load(feat_path)
n_lat = 5 if args.debug else 50


def cls_rows(base, method, proba_raw, proba_cal, y, extra):
    rows = []
    for variant, p in (("raw", proba_raw), ("cal", proba_cal)):
        rows.append({**base, "task": "cls", "method": method, "variant": variant,
                     **M.cls_metrics(p, y), **extra})
    return rows


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _strat(ids, n):
    """n slices per class (debug only; subsets of disjoint sets stay disjoint)."""
    return np.concatenate([ids[y_all[ids] == c][:n] for c in range(3)])


def run_fold(seed, fold, tr, va, te):
    if args.debug:
        tr, va, te = _strat(tr, 30), _strat(va, 10), _strat(te, 10)
    base = dict(seed=seed, fold=fold, n_train=len(tr), n_test=len(te))
    rows, lat_idx = [], te[:n_lat]
    gt_te = data.m256[torch.from_numpy(te)][:, 0].numpy()
    y_te, y_va = y_all[te], y_all[va]

    # ------------------------------ M2: segmentation baselines & S2 ------------------------------
    t0 = time.time(); pred = D.otsu_masks(data, te)
    dice, iou = M.dice_iou(pred, gt_te)
    lat = D.time_fn(lambda i: D.otsu_masks(data, np.array([i])), lat_idx)
    rows.append({**base, "task": "seg", "method": "S0_Otsu", "variant": "na", "dice": dice.mean(),
                 "iou": iou.mean(), **{f"dice_c{c}": dice[y_te == c].mean() for c in range(3)},
                 "latency_ms": lat, "params_m": 0.0, "train_time_s": 0.0})
    np.savez(out / "preds" / f"seg_S0_Otsu_s{seed}_f{fold}.npz", idx=te, dice=dice)

    boxes_va = boxes_te = None
    for name, pre in (("S1_UNet_scratch", False), ("S2_UNet_pretrained", True)):
        t0 = time.time()
        model = D.train_seg(data, tr, va, pre, seed, epochs=args.seg_epochs)
        tt = time.time() - t0
        pred, b_te = D.predict_seg(model, data, te)
        dice, iou = M.dice_iou(pred, gt_te)
        lat = D.time_fn(lambda i: D.predict_seg(model, data, np.array([i])), lat_idx)
        rows.append({**base, "task": "seg", "method": name, "variant": "na", "dice": dice.mean(),
                     "iou": iou.mean(), **{f"dice_c{c}": dice[y_te == c].mean() for c in range(3)},
                     "latency_ms": lat, "params_m": D.count_params(model), "train_time_s": tt})
        np.savez(out / "preds" / f"seg_{name}_s{seed}_f{fold}.npz", idx=te, dice=dice)
        if pre:  # S2 provides the ROIs for the classifier cascade
            _, boxes_va = D.predict_seg(model, data, va)
            boxes_te, seg_model = b_te, model
        else:
            del model
        if DEV_CUDA:
            torch.cuda.empty_cache()
    roi_fallback = float(np.mean([boxes_te[int(i)] is None for i in te]))

    # ------------------------------ B1: handcrafted features + LightGBM ------------------------------
    t0 = time.time()
    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=15, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.5, class_weight="balanced",
                             random_state=seed, verbose=-1)
    clf.fit(FEATS[tr], y_all[tr], eval_set=[(FEATS[va], y_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)])
    tt = time.time() - t0
    p_va, p_te = clf.predict_proba(FEATS[va]), clf.predict_proba(FEATS[te])
    T = M.fit_temperature(np.log(np.clip(p_va, 1e-9, 1)), y_va)
    p_cal = softmax(np.log(np.clip(p_te, 1e-9, 1)) / T)
    lat = D.time_fn(lambda i: clf.predict_proba(handcrafted_one(data.x512[i].numpy())[None]), lat_idx)
    rows += cls_rows(base, "B1_Handcrafted_LGBM", p_te, p_cal, y_te,
                     dict(latency_ms=lat, params_m=np.nan, train_time_s=tt, temperature=T))
    np.savez(out / "preds" / f"cls_B1_Handcrafted_LGBM_s{seed}_f{fold}.npz", idx=te, y=y_te,
             proba_raw=p_te, proba_cal=p_cal)

    # ------------------------------ M1: CNN classifiers ------------------------------
    configs = [("B2_ResNet18_full", "full", True), ("A3_ResNet18_scratch", "full", False),
               ("A1_ROI_only", "roi", True), ("P_ROI_fusion", "fusion", True)]
    gt_b_te = D.gt_boxes(data, te)
    for name, mode, pre in configs:
        t0 = time.time()
        model = D.train_cls(data, tr, va, mode, pre, seed, val_boxes=boxes_va, epochs=args.cls_epochs)
        tt = time.time() - t0
        z_va = D.predict_cls(model, data, va, mode, boxes_va)
        z_te = D.predict_cls(model, data, te, mode, boxes_te)
        T = M.fit_temperature(z_va, y_va)
        p_raw, p_cal = softmax(z_te), softmax(z_te / T)

        if mode == "full":
            fn = lambda i: D.predict_cls(model, data, np.array([i]), mode)
            params = D.count_params(model)
        else:   # cascade: segmentation + ROI + classifier, end to end
            def fn(i):
                _, b = D.predict_seg(seg_model, data, np.array([i]))
                D.predict_cls(model, data, np.array([i]), mode, b)
            params = D.count_params(model, seg_model)
        if DEV_CUDA:
            torch.cuda.reset_peak_memory_stats()
        lat = D.time_fn(fn, lat_idx)
        mem = torch.cuda.max_memory_allocated() / 2**20 if DEV_CUDA else np.nan
        extra = dict(latency_ms=lat, params_m=params, peak_mem_mb=mem, train_time_s=tt, temperature=T,
                     roi_fallback_rate=roi_fallback if mode != "full" else np.nan)
        rows += cls_rows(base, name, p_raw, p_cal, y_te, extra)
        np.savez(out / "preds" / f"cls_{name}_s{seed}_f{fold}.npz", idx=te, y=y_te,
                 proba_raw=p_raw, proba_cal=p_cal)

        if name == "P_ROI_fusion":  # A2: same model, ground-truth ROI at test time (upper bound)
            z_or = D.predict_cls(model, data, te, mode, gt_b_te)
            rows += cls_rows(base, "A2_fusion_oracleROI", softmax(z_or), softmax(z_or / T), y_te,
                             dict(latency_ms=np.nan, params_m=params, temperature=T))
            np.savez(out / "preds" / f"cls_A2_fusion_oracleROI_s{seed}_f{fold}.npz", idx=te, y=y_te,
                     proba_raw=softmax(z_or), proba_cal=softmax(z_or / T))
        del model
        if DEV_CUDA:
            torch.cuda.empty_cache()
    return rows


DEV_CUDA = D.DEV == "cuda"
done = set()
if csv_path.exists():
    prev = pd.read_csv(csv_path)
    done = set(zip(prev.seed, prev.fold))
for (seed, fold), (tr, va, te) in splits.items():
    if fold not in args.folds or (seed, fold) in done:
        continue
    print(f"== seed {seed} fold {fold}  train {len(tr)} val {len(va)} test {len(te)} ==", flush=True)
    rows = run_fold(seed, fold, tr, va, te)
    pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
print("finished ->", csv_path)
