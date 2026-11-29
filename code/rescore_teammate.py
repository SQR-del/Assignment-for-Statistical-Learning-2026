"""Recompute the teammate objective (main-branch口径) from saved per-row errors.

The new口径 only changes the summary formula, so existing ``rows.csv`` files can
be rescored exactly without retraining:

    objective = mean(V1w / 1.1625, A / 0.9402)      lower is better

Usage:
    python code/rescore_teammate.py                 # merge results/benchmark_teammate_raw*.csv
    python code/rescore_teammate.py --methods       # also rescore methods/*/rows.csv -> scores.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import common as C  # noqa: E402
import teammate_metric as TM  # noqa: E402


def _md(S):
    cols = ["objective", "A", "A15", "V1w", "V1"]
    cols = [c for c in cols if c in S.columns]
    lines = ["| model | " + " | ".join(cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for m, r in S.iterrows():
        lines.append(f"| {m} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="*", default=None)
    ap.add_argument("--methods", action="store_true")
    a = ap.parse_args()
    paths = a.raw or sorted(glob.glob(os.path.join(C.RESULTS_DIR, "benchmark_teammate_raw*.csv")))
    R, S = TM.rescore_raw(paths, out_dir=C.RESULTS_DIR)
    with open(os.path.join(C.RESULTS_DIR, "benchmark_teammate_summary.md"), "w",
              encoding="utf-8") as f:
        f.write("# Teammate objective (main branch: A / 0.9402, V1w / 1.1625)\n\n")
        f.write(_md(S))
        f.write("\n> Not scored (N/A): `bayesridge` (BayesianRidge is single-output), "
                "`extra_trees` / `random_forest` / `xgb_multi` (18,211-output trees are "
                "not feasible; `pca_rf` / `pca_xgb` are the practical tree baselines).\n")
    print(S.round(4).to_string())
    if a.methods:
        for path in sorted(glob.glob(os.path.join(ROOT, "methods", "*", "rows.csv"))):
            df = pd.read_csv(path)
            if not {"proto", "name", "row", "err"}.issubset(df.columns):
                continue
            s = TM.summarize(df)
            sp = os.path.join(os.path.dirname(path), "scores.json")
            old = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}
            params = old.get("params")
            keep = {k: v for k, v in old.items()
                    if k not in {"A", "A15", "V1", "V1w", "objective"} and not k.startswith("A_")}
            keep.update(s)
            if params is not None:
                keep["params"] = params
            json.dump(keep, open(sp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
            print(f"rescored {os.path.basename(os.path.dirname(path))}: objective={s['objective']}")


if __name__ == "__main__":
    main()
