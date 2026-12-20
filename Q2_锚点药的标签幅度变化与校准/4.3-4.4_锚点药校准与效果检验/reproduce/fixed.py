"""Recompute the fixed-panel report from fits, without reading the report tables."""
from pathlib import Path

import numpy as np
import pandas as pd

from anchor_check import G, Q, anc, fit, full, panel, raw_band, rows, tag, target, trans, truth
from verify import METHODS, paired_results

CELLS = dict(zip(truth, ["NK", "CD4", "CD8", "Treg"]))
ITEMS = {name: f"A{i:02d}" for i, name in enumerate(anc, 1)}
BANDS = {"weak": "弱响应", "mid": "中间组", "strong": "强响应"}


def evaluate(ct):
    small = panel(ct, 0)
    y0 = small["y"]
    estimates = [
        y0,
        trans(small["b"] / small["se"], small["nu_mix"]),
        trans(small["b"] / small["mix"], small["df"]),
        trans(small["b"] / small["mix"], small["nu_mix"]),
    ]
    # Only evaluation uses the full-panel labels. Match by item, not row number.
    ref = full(ct)
    y = ref["y"][[ref["names"].index(name) for name in small["names"]]]
    base = rows(y0)
    observed = 100 * (rows(y) / base - 1)
    bands = raw_band(ct, base)
    for method, pred in zip(METHODS, estimates):
        calibrated = 100 * (rows(pred) / base - 1)
        diff = np.abs(pred) - np.abs(y)
        yield pd.DataFrame({
            "cell": CELLS[ct],
            "item": [ITEMS[name] for name in small["names"]],
            "band": [BANDS[b] for b in bands],
            "method": method,
            "observed": observed,
            "calibrated": calibrated,
            "abs_pp": np.abs(calibrated - observed),
            "gene_mae": np.abs(diff).mean(axis=1),
            "signed_rmse": rows(pred - y),
            "amplitude_rmse": rows(diff),
        })


def standard_errors():
    """Group fitted SEs by mean log count in the 48 control wells."""
    cache = Q / "cache_official"
    order = pd.Index((cache / "genes.txt").read_text().splitlines()).get_indexer(G)
    assert (order >= 0).all()
    records = []
    for ct in target:
        current = fit(Q / "official_fit" / tag(ct))
        three = current["wells"] == 3
        median = np.median(current["se"][three], axis=0)
        samples = pd.read_csv(cache / (tag(ct) + "_samples.csv"))
        counts = np.fromfile(cache / (tag(ct) + ".i32"), "<i4").reshape(len(samples), len(G))
        controls = counts[samples.sm_name.eq("Dimethyl Sulfoxide").to_numpy()][:, order]
        assert len(controls) == 48
        keep = np.flatnonzero((controls > 0).sum(axis=0) >= 24)
        base = np.log2(controls[:, keep] + 0.5).mean(axis=0)
        for i, group in enumerate(np.array_split(keep[np.argsort(base)], 5), 1):
            records.append([ct, i, np.median(median[group]), len(keep), three.sum()])
    return pd.DataFrame(records, columns=["cell", "quintile", "median_se", "count_genes", "count_drugs"])


if __name__ == "__main__":
    result = pd.concat([frame for ct in truth for frame in evaluate(ct)])
    assert result.groupby("method").size().eq(58).all()
    result["method"] = pd.Categorical(result.method, METHODS, ordered=True)
    result["cell"] = pd.Categorical(result.cell, list(CELLS.values()), ordered=True)
    result = result.sort_values(["cell", "item", "method"])
    result.to_csv("calibration.csv", index=False, float_format="%.12g")
    paired_results(result).to_csv("paired.csv", index=False, float_format="%.12g")
    standard_errors().to_csv("standard_error.csv", index=False, float_format="%.12g")
    print("Saved calibration.csv, paired.csv and standard_error.csv in", Path.cwd())
