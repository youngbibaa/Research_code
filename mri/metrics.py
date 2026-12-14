"""Metrics: classification, calibration, selective prediction, segmentation."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017): T minimising NLL on validation data."""
    def nll(logT):
        return -log_softmax(logits / np.exp(logT), axis=1)[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def nll(proba, y):
    return float(-np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(proba, y):
    onehot = np.eye(proba.shape[1])[y]
    return float(((proba - onehot) ** 2).sum(1).mean())


def ece(proba, y, n_bins=15):
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(e)


def risk_coverage(proba, y):
    """Selective risk (error rate among kept cases) vs coverage, most confident first."""
    conf, correct = proba.max(1), (proba.argmax(1) == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[order]
    k = np.arange(1, len(err) + 1)
    return k / len(err), np.cumsum(err) / k


def selective_accuracy(proba, y, coverage):
    cov, risk = risk_coverage(proba, y)
    i = max(int(np.ceil(coverage * len(y))) - 1, 0)
    return float(1.0 - risk[i])


def aurc(proba, y):
    return float(risk_coverage(proba, y)[1].mean())


def cls_metrics(proba, y):
    pred = proba.argmax(1)
    try:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except ValueError:  # a class missing in y (only in debug mode)
        auc = np.nan
    return dict(
        macro_f1=f1_score(y, pred, average="macro"),
        acc=float((pred == y).mean()),
        bal_acc=balanced_accuracy_score(y, pred),
        macro_auc=auc,
        ece=ece(proba, y), brier=brier(proba, y), nll=nll(proba, y),
        aurc=aurc(proba, y),
        sel_acc_90=selective_accuracy(proba, y, 0.9),
        sel_acc_80=selective_accuracy(proba, y, 0.8),
    )


def dice_iou(pred, gt):
    """Per-slice Dice and IoU for boolean arrays (n, H, W)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum((1, 2)).astype(float)
    a, b = pred.sum((1, 2)).astype(float), gt.sum((1, 2)).astype(float)
    dice = np.where(a + b == 0, 1.0, 2 * inter / np.maximum(a + b, 1))
    iou = np.where(a + b == 0, 1.0, inter / np.maximum(a + b - inter, 1))
    return dice, iou
