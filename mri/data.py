"""Data loading, per-image normalisation and PATIENT-LEVEL splits.

Dataset: Cheng et al., brain tumour dataset (Figshare): 3,064 T1-weighted
contrast-enhanced slices from 233 patients, labels 1=meningioma, 2=glioma,
3=pituitary, one tumour mask per slice, patient id (PID) stored in every .mat.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["meningioma", "glioma", "pituitary"]
SIZE = 512


def _read_mat(path):
    import h5py  # files are MATLAB v7.3 (HDF5)
    from skimage.transform import resize

    with h5py.File(path, "r") as f:
        d = f["cjdata"]
        label = int(np.array(d["label"]).squeeze()) - 1
        pid = "".join(chr(int(c)) for c in np.array(d["PID"]).squeeze())
        img = np.array(d["image"]).T.astype(np.float32)
        msk = np.array(d["tumorMask"]).T.astype(np.float32)
    if img.shape != (SIZE, SIZE):
        img = resize(img, (SIZE, SIZE), order=1, preserve_range=True)
        msk = resize(msk, (SIZE, SIZE), order=0, preserve_range=True)
    return img, (msk > 0.5).astype(np.uint8), label, pid


def normalise(img):
    """Per-image percentile normalisation -> [0, 1].
    Uses statistics of the image itself only, so nothing is shared between
    training and test data (no dataset-level normalisation leakage)."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def build_cache(raw_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(raw_dir).glob("*.mat"), key=lambda p: int(p.stem))
    assert files, f"no .mat files found in {raw_dir}"
    n = len(files)
    x = np.zeros((n, SIZE, SIZE), np.float16)
    m = np.zeros((n, SIZE, SIZE), np.uint8)
    rows = []
    for i, p in enumerate(files):
        img, msk, label, pid = _read_mat(p)
        x[i], m[i] = normalise(img), msk
        rows.append(dict(idx=i, file=p.name, pid=pid, label=label))
    np.save(out / "x512.npy", x)
    np.save(out / "m512.npy", m)
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "meta.csv", index=False)
    return meta


def make_splits(meta, seeds=(0, 1, 2), k=5, n_inner=6):
    """Repeated stratified GROUP k-fold: groups = patients.

    Returns {(seed, fold): (train_idx, val_idx, test_idx)}. The validation set
    (~1/n_inner of the training patients) is used ONLY for early stopping and
    temperature scaling. Disjointness of patients is asserted for every split.
    """
    y, g = meta["label"].values, meta["pid"].values
    out = {}
    for s in seeds:
        outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        for f, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, g)):
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=s)
            a, b = next(iter(inner.split(np.zeros(len(tr)), y[tr], g[tr])))
            tr_i, va_i = tr[a], tr[b]
            P = lambda ids: set(g[ids])
            assert not (P(tr_i) & P(te)) and not (P(va_i) & P(te)) and not (P(tr_i) & P(va_i)), \
                "patient leakage between splits"
            out[(s, f)] = (tr_i, va_i, te)
    return out


def splits_to_frame(splits):
    rows = []
    for (s, f), (tr, va, te) in splits.items():
        for role, ids in (("train", tr), ("val", va), ("test", te)):
            rows += [dict(seed=s, fold=f, role=role, idx=int(i)) for i in ids]
    return pd.DataFrame(rows)
