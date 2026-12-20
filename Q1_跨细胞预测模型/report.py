"""Recompute Table 2 and Figure 5 from the saved errors, without fitting models."""
import sys
from pathlib import Path

import pandas as pd

Q1 = Path(__file__).resolve().parent
COMMON = Q1.parent / "00_数据探索与内部验证"
VALIDATION = COMMON / "2_如何在训练数据中检验泛化"
sys.path.insert(0, str(VALIDATION))
from harness import summarize

# Display the nine models in the order of Table 2.
order = ["00", "23", "05a", "16", "18", "11", "13", "14", "15"]
folders = {p.parent.name.split("_")[0]: p.parent for p in (Q1 / "模型").glob("*/*/rows.csv")}
scores = pd.read_csv(COMMON / "赛后评分/kaggle_scores.csv")
valid = scores[scores.valid].drop_duplicates("method_folder", keep="last").copy()
valid.index = valid.method_folder.str.split("/").str[-1]


def metrics(name, errors):
    m = summarize(errors, rounded=False)
    record = valid.loc[name]
    return dict(model=name, A=m["A"], Vweak=m["V1w"], Vall=m["V1"],
                S=m["objective"], private=record.private, public=record.public)


main = pd.DataFrame([metrics(folders[i].name, pd.read_csv(folders[i] / "rows.csv")) for i in order])
print("表 2  跨细胞预测模型")
print(main.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Figure 5 excludes the zero baseline. The 03 column is used only in Q3.
extra = pd.read_csv(VALIDATION / "results/补充模型逐行误差.csv")
additional = [
    metrics(name, extra[["proto", "name", "row", name]].rename(columns={name: "err"}))
    for name in extra.columns[3:] if name != "03_其他细胞中同药均值"
]
learned = pd.concat([main.iloc[1:], pd.DataFrame(additional)], ignore_index=True).sort_values("S")
assert len(learned) == learned.model.nunique() == 21
for subset in (learned, learned.head(15)):
    print("图 5  Spearman n =", len(subset))
    print(subset[["A", "Vweak", "Vall", "S", "private", "public"]].corr("spearman").iloc[:4, -2:].round(4))
