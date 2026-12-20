"""Recalculate Table 2 and rank correlations from the method-level results."""
import sys
from pathlib import Path

import pandas as pd

Q1 = Path(__file__).resolve().parent
ROOT = Q1.parent
sys.path.insert(0, str(ROOT / "00_数据探索与内部验证/2_如何在训练数据中检验泛化"))
from harness import summarize

scores = pd.read_csv(ROOT / "00_数据探索与内部验证/赛后评分/kaggle_scores.csv")
valid = scores[scores.valid].copy()
official = valid.drop_duplicates("method_folder", keep="last")
rows = []
for record in official.itertuples():
    folder = Q1 / "模型" / record.method_folder
    if not (folder / "scores.json").is_file():  # historical validation-only exports
        continue
    name = folder.name
    data = pd.read_csv(folder / "rows.csv")
    scores = summarize(data)
    a = data[data.proto == "A"].groupby("name").err.mean().mean()
    v = data[data.proto == "V1"].copy()
    v["target"] = v.name.str.split("|", regex=False).str[0]
    weak = v[v.name.str.endswith("|weak")].groupby("target").err.mean().mean()
    full = v.groupby("target").err.mean().mean()
    s = (a / .9402 + weak / 1.1625) / 2
    assert round(s, 4) == scores["objective"]
    rows.append([name, a, weak, full, s, record.private, record.public])
models = pd.DataFrame(rows, columns=["model", "A", "Vweak", "Vall", "S", "private", "public"])
models["id"] = models.model.str.split("_").str[0]
order = ["00", "23", "05a", "16", "18", "11", "13", "14", "15"]
main = models[models.model != "05a_KRR-v1归一化基准"].set_index("id").loc[order]
print(main.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
learned = models[~models.id.isin(["00", "01", "02", "03", "04"])].sort_values("S")
assert len(learned) == 21
for subset in (learned, learned.head(15)):
    print("Spearman n =", len(subset))
    print(subset[["A", "Vweak", "Vall", "S", "private", "public"]].corr("spearman").iloc[:4, -2:].round(4))
