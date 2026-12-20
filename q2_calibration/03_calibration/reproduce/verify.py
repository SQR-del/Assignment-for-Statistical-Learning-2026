"""Check the fixed-anchor results with only NumPy, pandas and the distributed CSVs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ["不校准", "只调自由度", "只调标准误", "两者都调"]
METRICS = {
    "signed_rmse": "带符号标签MRRMSE",
    "amplitude_rmse": "逐基因幅度的组合内 RMSE 均值",
    "gene_mae": "逐基因幅度MAE",
}
ROOT = Path(__file__).resolve().parents[1]


def paired_results(frame):
    # Resample the 15 items jointly across cells. Two have only three observations.
    items = sorted(frame.item.unique())
    n = len(items)
    freq = np.random.default_rng(20261217).multinomial(n, np.full(n, 1 / n), size=20000)
    output = []
    for col, metric in METRICS.items():
        wide = frame.pivot(index=["item", "cell"], columns="method", values=col)
        for i, j in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]:
            a, b = METHODS[i], METHODS[j]
            diff = wide[a] - wide[b]
            grouped = diff.groupby(level="item").agg(["sum", "size"]).loc[items]
            sums = grouped["sum"].to_numpy()
            sizes = grouped["size"].to_numpy()
            boot = (freq @ sums) / (freq @ sizes)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            omit = (diff.sum() - sums) / (len(diff) - sizes)
            output.append([metric, a, b, diff.mean(), lo, hi, omit.min(), omit.max()])
    columns = ["误差指标", "方法A", "方法B", "误差差值A减B", "95%区间下限", "95%区间上限",
               "每次去掉一种锚点药的最小差值", "每次去掉一种锚点药的最大差值"]
    return pd.DataFrame(output, columns=columns)


def verify(directory):
    data = pd.read_csv(directory / "calibration.csv")
    keys = ["cell", "item", "method"]
    assert not data.duplicated(keys).any()
    assert set(data.method) == set(METHODS)
    assert data.item.nunique() == 15 and len(data) == 58 * 4
    assert data.groupby(["cell", "item"]).size().eq(4).all()
    assert data.groupby("cell").item.nunique().to_dict() == {
        "NK": 15, "CD4": 15, "CD8": 13, "Treg": 15,
    }
    np.testing.assert_allclose((data.calibrated - data.observed).abs(), data.abs_pp, atol=2e-8)

    # Compare every row with the separate anchor backtest, which stores fractions.
    back = pd.read_csv(ROOT / "row_estimates" / "anchor_backtest.csv").query("rep == 0").copy()
    back["cell"] = back.cell_type.map({"NK cells": "NK", "T cells CD4+": "CD4",
                                      "T cells CD8+": "CD8", "T regulatory cells": "Treg"})
    ids = {s: f"A{i:02d}" for i, s in enumerate(sorted(back.sm_name.unique()), 1)}
    back["item"] = back.sm_name.map(ids)
    back["unchanged"] = 0.
    assert len(back) == 58
    for name, key in zip(METHODS, ["unchanged", "df_only", "se_only", "mix"]):
        sub = data[data.method == name].merge(back, on=["cell", "item"], validate="one_to_one",
                                              suffixes=("", "_raw"))
        assert len(sub) == 58
        np.testing.assert_allclose(sub.observed, sub.observed_raw * 100, atol=1e-6)
        np.testing.assert_allclose(sub.calibrated, sub[key] * 100, atol=1e-6)

    table = data.groupby("method")[["abs_pp", "gene_mae"]].mean().loc[METHODS]
    np.testing.assert_allclose(table.abs_pp, [12.83, 10.70, 8.72, 6.85], atol=0.005)
    np.testing.assert_allclose(table.gene_mae, [.1716, .1551, .1435, .1378], atol=0.00005)
    print(table.round(6).to_string())
    print("联合校准相对不校准的降幅 (%)")
    by_cell = data.groupby(["cell", "method"])[["abs_pp", "gene_mae"]].mean()
    print(((1 - by_cell.xs(METHODS[3], level=1) / by_cell.xs(METHODS[0], level=1)) * 100).round(1))
    expected = pd.read_csv(ROOT / "paired.csv")
    pd.testing.assert_frame_equal(paired_results(data), expected, atol=1e-7, rtol=1e-6)
    se = pd.read_csv(directory / "standard_error.csv")
    print("按基础表达量分组的标准误中位数")
    print(se.pivot(index="cell", columns="quintile", values="median_se").round(3))
    if directory != ROOT:
        pd.testing.assert_frame_equal(se, pd.read_csv(ROOT / "standard_error.csv"), atol=1e-7)
        pd.testing.assert_frame_equal(pd.read_csv(directory / "paired.csv"), expected,
                                      atol=1e-7, rtol=1e-6)
        reference = pd.read_csv(ROOT / "calibration.csv")
        pd.testing.assert_frame_equal(data.sort_values(keys).reset_index(drop=True),
                                      reference.sort_values(keys).reset_index(drop=True),
                                      atol=1e-6, rtol=1e-6)
    print("通过核对：58 个组合，4 种方法，15 项配对比较。")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT)
