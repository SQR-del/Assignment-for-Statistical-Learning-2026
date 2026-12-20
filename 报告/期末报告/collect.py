"""从当前仓库的逐行结果生成第 1–4 节所用的统计表。"""
import json
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
D = HERE / "data"
D.mkdir(exist_ok=True)
EDA = ROOT / "00_数据探索与内部验证/1_研究问题与数据/outputs"
Q2 = ROOT / "Q2_锚点药的标签幅度变化与校准/4.3-4.4_锚点药校准与效果检验"

# The public summary preserves all 200 bins. Recompute them if raw data are available.
train = ROOT / "data/de_train.parquet"
if train.is_file():
    df = pd.read_parquet(train)
    genes = [c for c in df if c not in ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
    a = df.loc[~df.control, genes].to_numpy(dtype=float)
    assert a.shape == (602, 18211)
    hist = dict(total=int(a.size), below_one=int((np.abs(a) < 1).sum()),
                pos=int((a > 0).sum()), neg=int((a < 0).sum()))
    for key, values in [("absolute", np.abs(a)), ("signed", a)]:
        counts, edges = np.histogram(values, bins=200)
        hist[key] = dict(counts=counts.tolist(), minimum=float(edges[0]), maximum=float(edges[-1]))
    (D / "label_histogram.json").write_text(json.dumps(hist, indent=2) + "\n", encoding="utf8")
else:
    print("图 1 沿用随稿的 200 个分箱。提供 data/de_train.parquet 可重新分箱。")
    assert (D / "label_histogram.json").is_file()

eda = pd.read_csv(EDA / "row_rms.csv")
eda.loc[~eda.control, ["cell_type", "rms", "frac_abs_lt1"]].to_csv(
    D / "eda.csv", index=False, float_format="%.14g")
shutil.copyfile(EDA / "corr_tnk.csv", D / "corr.csv")

# Use Q1's unrounded scores. The eight learning models in Table 2 overlap Figure 5.
q1 = runpy.run_path(str(ROOT / "Q1_跨细胞预测模型/report.py"))
models = pd.concat([q1["main"].iloc[:1], q1["learned"]], ignore_index=True)
models = models.rename(columns={"S": "objective"})
models.insert(1, "family", np.where(models.model.str.startswith("00_"), "baseline", "learning"))
assert len(models) == models.model.nunique() == 22
models.to_csv(D / "models.csv", index=False, float_format="%.14g")

for table in ("calibration.csv", "standard_error.csv", "paired.csv"):
    shutil.copyfile(Q2 / table, D / table)
print("已汇总第 1–4 节", D)
