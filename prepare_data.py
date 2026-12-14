"""Step 1: convert the raw Figshare .mat files to a compact cache and write the patient-level splits.
Usage: python prepare_data.py --raw /path/to/mat_files --cache cache
"""
import argparse
from pathlib import Path

from mri.data import build_cache, make_splits, splits_to_frame

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True, help="folder with all *.mat files (1.mat ... 3064.mat)")
ap.add_argument("--cache", default="cache")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
a = ap.parse_args()

meta = build_cache(a.raw, a.cache)
print(f"slices: {len(meta)}  patients: {meta.pid.nunique()}")
print(meta.groupby("label").agg(slices=("idx", "size"), patients=("pid", "nunique")))
splits_to_frame(make_splits(meta, a.seeds)).to_csv(Path(a.cache) / "splits.csv", index=False)
print("splits written (patient disjointness asserted).")
