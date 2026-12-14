"""Step 3: statistics, figures and Research_Experiments.xlsx from results/metrics_long.csv.

Statistics
  * mean +- SD over folds (and seeds);
  * Nadeau-Bengio corrected resampled t-test on paired fold differences (+ Holm correction);
  * patient-cluster bootstrap CIs (slices of one patient are resampled together).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from scipy import stats
from sklearn.metrics import f1_score

from mri import metrics as M
from mri.data import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--cache", default="cache")
ap.add_argument("--figures", default="figures")
ap.add_argument("--xlsx", default="Research_Experiments.xlsx")
ap.add_argument("--metrics", default="metrics_long.csv")
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()
res, figs = Path(a.results), Path(a.figures)
figs.mkdir(exist_ok=True)
df = pd.read_csv(res / a.metrics)
meta = pd.read_csv(Path(a.cache) / "meta.csv") if (Path(a.cache) / "meta.csv").exists() else None

CLS_M = ["macro_f1", "acc", "bal_acc", "macro_auc", "ece", "brier", "nll", "aurc", "sel_acc_90", "sel_acc_80"]
SEG_M = ["dice", "iou", "dice_c0", "dice_c1", "dice_c2"]
COST = ["latency_ms", "params_m", "peak_mem_mb", "train_time_s"]
LABEL = {"B1_Handcrafted_LGBM": "B1 handcrafted+LGBM", "B2_ResNet18_full": "B2 ResNet-18 (full)",
         "A3_ResNet18_scratch": "A3 no pretraining", "A1_ROI_only": "A1 ROI only",
         "P_ROI_fusion": "P ROI fusion (proposed)", "A2_fusion_oracleROI": "A2 oracle ROI",
         "S0_Otsu": "S0 Otsu", "S1_UNet_scratch": "S1 U-Net scratch", "S2_UNet_pretrained": "S2 U-Net pretrained"}
ORDER_CLS = ["B1_Handcrafted_LGBM", "B2_ResNet18_full", "A3_ResNet18_scratch", "A1_ROI_only",
             "P_ROI_fusion", "A2_fusion_oracleROI"]
ORDER_SEG = ["S0_Otsu", "S1_UNet_scratch", "S2_UNet_pretrained"]


# ------------------------------------------------------------------ tests ----
def nb_test(x, z, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test on paired differences x - z over J runs."""
    d = np.asarray(x) - np.asarray(z)
    J = len(d)
    var = d.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * var)
    if se == 0:
        return d.mean(), np.nan, np.nan, np.nan, np.nan
    t = d.mean() / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, t, p


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def get(task, method, variant, metric):
    s = df[(df.task == task) & (df.method == method) & (df.variant == variant)]
    return s.sort_values(["seed", "fold"]).set_index(["seed", "fold"])[metric]


PAIRS = [  # (task, A, variantA, B, variantB, metric)
    ("cls", "P_ROI_fusion", "cal", "B2_ResNet18_full", "cal", "macro_f1"),
    ("cls", "P_ROI_fusion", "cal", "B1_Handcrafted_LGBM", "cal", "macro_f1"),
    ("cls", "B2_ResNet18_full", "cal", "B1_Handcrafted_LGBM", "cal", "macro_f1"),
    ("cls", "B2_ResNet18_full", "cal", "A3_ResNet18_scratch", "cal", "macro_f1"),
    ("cls", "P_ROI_fusion", "cal", "A1_ROI_only", "cal", "macro_f1"),
    ("cls", "A2_fusion_oracleROI", "cal", "P_ROI_fusion", "cal", "macro_f1"),
    ("cls", "P_ROI_fusion", "cal", "P_ROI_fusion", "raw", "ece"),
    ("cls", "B2_ResNet18_full", "cal", "B2_ResNet18_full", "raw", "ece"),
    ("cls", "P_ROI_fusion", "cal", "B2_ResNet18_full", "cal", "aurc"),
    ("seg", "S2_UNet_pretrained", "na", "S1_UNet_scratch", "na", "dice"),
    ("seg", "S2_UNet_pretrained", "na", "S0_Otsu", "na", "dice"),
]


def pair_table():
    rows = []
    for task, m1, v1, m2, v2, metric in PAIRS:
        try:
            x, z = get(task, m1, v1, metric), get(task, m2, v2, metric)
        except KeyError:
            continue
        idx = x.index.intersection(z.index)
        if len(idx) < 3:
            continue
        sub = df[(df.task == task) & (df.method == m1) & (df.variant == v1)].set_index(["seed", "fold"]).loc[idx]
        diff, lo, hi, t, p = nb_test(x.loc[idx], z.loc[idx], sub.n_train.mean(), sub.n_test.mean())
        rows.append(dict(task=task, metric=metric, A=f"{m1}/{v1}", B=f"{m2}/{v2}", n_runs=len(idx),
                         mean_diff=diff, ci95_low=lo, ci95_high=hi, t=t, p_raw=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p_raw.fillna(1.0).values)
    return out


# -------------------------------------------------------- pooled predictions ----
def pooled(method, variant="cal", seed=0):
    fs = sorted((res / "preds").glob(f"cls_{method}_s{seed}_f*.npz"))
    if not fs:
        return None
    z = [np.load(f) for f in fs]
    idx = np.concatenate([q["idx"] for q in z])
    o = np.argsort(idx)
    return idx[o], np.concatenate([q["y"] for q in z])[o], np.concatenate([q[f"proba_{variant}"] for q in z])[o]


def cluster_bootstrap(methods, metric_fn, seed=0):
    """Patient-level bootstrap of one metric for several methods on identical resamples."""
    P = {m: pooled(m, seed=seed) for m in methods}
    P = {m: v for m, v in P.items() if v is not None}
    if not P or meta is None:
        return {}, {}
    idx0 = next(iter(P.values()))[0]
    groups = pd.Series(np.arange(len(idx0))).groupby(meta.pid.values[idx0]).apply(np.array).values
    rng = np.random.default_rng(0)
    boots = {m: [] for m in P}
    for _ in range(a.n_boot):
        pos = np.concatenate(groups[rng.integers(0, len(groups), len(groups))])
        for m, (_, y, p) in P.items():
            boots[m].append(metric_fn(y[pos], p[pos]))
    return P, {m: np.array(b) for m, b in boots.items()}


macro_f1 = lambda y, p: f1_score(y, p.argmax(1), average="macro")

# ------------------------------------------------------------------ tables ----
summ = []
for (task, method, variant), g in df.groupby(["task", "method", "variant"]):
    cols = (CLS_M if task == "cls" else SEG_M) + COST + ["temperature", "roi_fallback_rate"]
    row = dict(task=task, method=method, variant=variant, n_runs=len(g))
    for c in cols:
        if c in g and g[c].notna().any():
            row[f"{c}_mean"], row[f"{c}_sd"] = g[c].mean(), g[c].std(ddof=1)
    summ.append(row)
summ = pd.DataFrame(summ)
summ.to_csv(res / "summary.csv", index=False)
pairs = pair_table()
pairs.to_csv(res / "pairwise_tests.csv", index=False)

boot_rows = []
P, B = cluster_bootstrap(ORDER_CLS, macro_f1)
for m, b in B.items():
    boot_rows.append(dict(comparison=m, metric="macro_f1", estimate=macro_f1(P[m][1], P[m][2]),
                          ci95_low=np.percentile(b, 2.5), ci95_high=np.percentile(b, 97.5)))
for m in ("B2_ResNet18_full", "B1_Handcrafted_LGBM", "A1_ROI_only"):
    if m in B and "P_ROI_fusion" in B:
        d = B["P_ROI_fusion"] - B[m]
        boot_rows.append(dict(comparison=f"P - {m}", metric="macro_f1", estimate=d.mean(),
                              ci95_low=np.percentile(d, 2.5), ci95_high=np.percentile(d, 97.5)))
boot = pd.DataFrame(boot_rows)
boot.to_csv(res / "bootstrap_ci.csv", index=False)

# ----------------------------------------------------------------- figures ----
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(figs / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(figs / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# 1: comparison + ablation, macro-F1 per fold
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ms = [m for m in ORDER_CLS if ((df.method == m) & (df.variant == "cal")).any()]
for k, m in enumerate(ms):
    v = get("cls", m, "cal", "macro_f1").values
    ax.bar(k, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, capsize=3,
           color="#1f4e9c" if m == "P_ROI_fusion" else "#9aa5b1", alpha=.9)
    ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-.15, .15, len(v)), v, s=6, c="k", zorder=3)
ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], rotation=35, ha="right")
ax.set_ylabel("Macro-F1 (patient-level CV)")
save(fig, "fig_compare")

# 2: confusion matrix of the proposed system (pooled over the folds of seed 0)
pm = pooled("P_ROI_fusion")
if pm is not None:
    _, y, p = pm
    cm = pd.crosstab(y, p.argmax(1)).reindex(index=range(3), columns=range(3), fill_value=0).values
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                    color="w" if cm[i, j] / cm[i].sum() > .5 else "k")
    ax.set_xticks(range(3), CLASSES, rotation=25); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    save(fig, "fig_confusion")

# 3: risk-coverage curves (selective prediction)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for m, c in (("B1_Handcrafted_LGBM", "#9aa5b1"), ("B2_ResNet18_full", "#e08a1e"), ("P_ROI_fusion", "#1f4e9c")):
    pm = pooled(m)
    if pm is not None:
        cov, risk = M.risk_coverage(pm[2], pm[1])
        ax.plot(cov, risk * 100, label=LABEL[m], color=c)
ax.set_xlabel("Coverage (fraction of slices answered)"); ax.set_ylabel("Selective risk = error rate (%)")
ax.legend(frameon=False)
save(fig, "fig_risk_coverage")

# 4: quality vs computational cost
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for m in ms:
    g = df[(df.method == m) & (df.variant == "cal")]
    if g.latency_ms.notna().any():
        ax.scatter(g.latency_ms.mean(), g.macro_f1.mean(), s=30 + 8 * (g.params_m.mean() if g.params_m.notna().any() else 5), alpha=.8)
        ax.annotate(LABEL[m].split(" ")[0], (g.latency_ms.mean(), g.macro_f1.mean()), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Latency per slice, batch 1 (ms, log)"); ax.set_ylabel("Macro-F1")
save(fig, "fig_quality_cost")

# 5: segmentation Dice per fold
fig, ax = plt.subplots(figsize=(3.2, 2.4))
data_ = [df[(df.task == "seg") & (df.method == m)].dice.values for m in ORDER_SEG]
if all(len(d) for d in data_):
    ax.boxplot(data_, tick_labels=[LABEL[m].split(" ")[0] for m in ORDER_SEG])
    ax.set_ylabel("Dice (mean per fold)")
    save(fig, "fig_seg_dice")

# -------------------------------------------------------------------- xlsx ----
wb = Workbook()
ws = wb.active
ws.title = "README"
for r in [
    "Research_Experiments.xlsx - generated by analyze.py from results/metrics_long.csv",
    "Sheet 'runs': one row per method x variant x seed x fold (raw output of run_experiments.py).",
    "Sheet 'summary': mean and SD are Excel FORMULAS over the 'runs' sheet (AVERAGE, STDEV).",
    "Sheet 'pairwise_tests': Nadeau-Bengio corrected resampled t-test, Holm-adjusted p.",
    "Sheet 'bootstrap_ci': patient-cluster bootstrap CI (seed 0, folds pooled).",
    "variant: raw = softmax probabilities, cal = after temperature scaling on validation patients.",
]:
    ws.append([r])

runs = df.sort_values(["task", "method", "variant", "seed", "fold"]).reset_index(drop=True)
wr = wb.create_sheet("runs")
wr.append(list(runs.columns))
for row in runs.itertuples(index=False):
    wr.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
for c in wr[1]:
    c.font = Font(bold=True)
col = {name: get_column_letter(i + 1) for i, name in enumerate(runs.columns)}

wsum = wb.create_sheet("summary")
metric_cols = [c for c in CLS_M + SEG_M + COST if c in runs.columns]
head = ["task", "method", "variant", "n_runs"] + [f"{m}_{s}" for m in metric_cols for s in ("mean", "sd")]
wsum.append(head)
for c in wsum[1]:
    c.font = Font(bold=True)
start = 2
for (task, method, variant), g in runs.groupby(["task", "method", "variant"], sort=False):
    r0, r1 = g.index[0] + 2, g.index[-1] + 2          # contiguous block in 'runs'
    row = [task, method, variant, f"=COUNTA(runs!{col['seed']}{r0}:{col['seed']}{r1})"]
    for m in metric_cols:
        if g[m].notna().any():
            rng_ = f"runs!{col[m]}{r0}:{col[m]}{r1}"
            row += [f"=AVERAGE({rng_})", f"=STDEV({rng_})"]
        else:
            row += [None, None]
    wsum.append(row)

for name, frame in (("pairwise_tests", pairs), ("bootstrap_ci", boot)):
    w = wb.create_sheet(name)
    w.append(list(frame.columns))
    for row in frame.itertuples(index=False):
        w.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
wb.save(a.xlsx)
print("wrote", a.xlsx, "and figures in", figs)
print(summ[["task", "method", "variant", "n_runs"]].to_string(index=False))
