"""Run with:  python -m pytest -q tests   (no dataset or GPU needed)."""
import numpy as np
import pandas as pd

from mri import metrics as M
from mri.data import make_splits


def _meta(n_pat=60, per=13, seed=0):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 3, n_pat)
    return pd.DataFrame({"idx": np.arange(n_pat * per), "pid": np.repeat([f"P{i}" for i in range(n_pat)], per),
                         "label": np.repeat(lab, per)})


def test_patient_level_splits_are_disjoint_and_cover_everything():
    meta = _meta()
    sp = make_splits(meta, seeds=(0, 1))
    for (s, f), (tr, va, te) in sp.items():
        g = meta.pid.values
        assert not set(g[tr]) & set(g[te]) and not set(g[va]) & set(g[te]) and not set(g[tr]) & set(g[va])
    for s in (0, 1):  # every slice is tested exactly once per seed
        tested = np.concatenate([sp[(s, f)][2] for f in range(5)])
        assert sorted(tested) == list(range(len(meta)))


def test_selective_metrics_perfect_ranking():
    y = np.array([0, 1, 2, 0]); p = np.eye(3)[[0, 1, 2, 1]] * .9 + .05  # last one wrong, least confident
    p[3] = [.3, .4, .3]
    assert M.selective_accuracy(p, y, 0.75) == 1.0 and M.aurc(p, y) < 0.25


def test_temperature_and_ece_are_sane():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 3)) * 4; y = (z + rng.normal(size=z.shape) * 6).argmax(1)  # over-confident
    T = M.fit_temperature(z, y)
    assert T > 1.0
    sm = lambda a: np.exp(a - a.max(1, keepdims=True)) / np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)
    assert M.ece(sm(z / T), y) < M.ece(sm(z), y)


def test_dice_iou():
    a = np.zeros((1, 8, 8), bool); a[0, :4] = True
    b = np.zeros((1, 8, 8), bool); b[0, 2:6] = True
    d, i = M.dice_iou(a, b)
    assert np.isclose(d[0], 0.5) and np.isclose(i[0], 1 / 3)
