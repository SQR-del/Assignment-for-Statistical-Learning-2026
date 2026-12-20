"""17_summarise.py  阶段 1 第 3 步：汇总。
(1) 伪药检验（事先定好的标准，见 16_debias.py 文件头）：每种细胞类型 16 个伪药，npmle、scale 相对 oracle 的偏差的平均值都在 ±5% 以内。
(2) 真实药的细胞抽样噪声下限（均方尺度，每行 = 全部 18,211 个基因上的平均）：
    - 主结果只用 in_scope 行（3 孔、每孔 >= 6 个细胞）；
    - 行的强度按这种药在 *其他* T/NK 细胞类型中的官方标签均方（平均）分三档，不用行自身（README 方案 3.5）；
      B/髓系的行同样按 4 种 T/NK 中的强度分档；
    - "下限占比" = floor_npmle / label_ms：标签自身的均方中，至少有多少来自 c 类细胞的抽样（全零预测的 MSE 就是 label_ms）。
输出: q3_noise/02_resampling/results/stage1_rows.csv, q3_noise/02_resampling/results/stage1_pseudo.csv, q3_noise/02_resampling/results/stage1_summary.txt
"""
import os, glob
import numpy as np, pandas as pd

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
CT = {"NK_cells": "NK cells", "T_cells_CD4_": "T cells CD4+", "T_cells_CD8_": "T cells CD8+",
      "T_regulatory_cells": "T regulatory cells", "B_cells": "B cells", "Myeloid_cells": "Myeloid cells"}
TNK = ["NK_cells", "T_cells_CD4_", "T_cells_CD8_", "T_regulatory_cells"]
log = open(os.path.join(Q3, "02_resampling/results", "stage1_summary.txt"), "w")
def say(s=""):
    print(s); log.write(s + "\n")

# ---------- (1) 伪药 ----------
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(Q3, "resample", "*__pseudo_*", "floors.csv")))], ignore_index=True)
P["cell_type"] = P.run.str.split("__pseudo_").str[0].map(CT); P["pseudo"] = P.run.str.split("__pseudo_").str[1]
for m in ("naive", "npmle", "scale"): P["rel_" + m] = P["floor_" + m] / P.oracle_null - 1
P.to_csv(os.path.join(Q3, "02_resampling/results", "stage1_pseudo.csv"), index=False)
say("== (1) 伪药检验：16 个 DMSO 伪药（信号为 0），下限估计相对 oracle 的偏差 ==")
say("%-20s %3s %9s %10s %10s %10s %9s %6s" % ("cell type", "n", "oracle", "naive", "npmle", "scale", "mean_k2", "PASS"))
g = P.groupby("cell_type")
for ct, d in g:
    ok = abs(d.rel_npmle.mean()) <= 0.05 and abs(d.rel_scale.mean()) <= 0.05
    say("%-20s %3d %9.4f %+9.1f%% %+9.1f%% %+9.1f%% %9.3f %6s" % (ct, len(d), d.oracle_null.mean(), 100 * d.rel_naive.mean(),
        100 * d.rel_npmle.mean(), 100 * d.rel_scale.mean(), d.mean_k2.mean(), ok))
say("   （各列为 16 个伪药的平均；逐个伪药的偏差范围见 stage1_pseudo.csv）")
for ct, d in g:
    say("   %-20s npmle 偏差范围 %+.1f%% ~ %+.1f%%，scale %+.1f%% ~ %+.1f%%" % (ct, 100 * d.rel_npmle.min(), 100 * d.rel_npmle.max(),
        100 * d.rel_scale.min(), 100 * d.rel_scale.max()))

# ---------- (2) 真实药 ----------
R = []
for t, ct in CT.items():
    d = pd.read_csv(os.path.join(Q3, "resample", t, "floors.csv")); d["cell_type"] = ct; d["tag"] = t
    rows = pd.read_csv(os.path.join(Q3, "resample", t, "rows.csv"))[["ci", "n_wells", "cells"]]
    R.append(d.merge(rows, on="ci"))
R = pd.concat(R, ignore_index=True)
ms = R.pivot_table(index="sm_name", columns="tag", values="label_ms")
def other_strength(r):
    cols = [c for c in TNK if c != r.tag and c in ms.columns]
    v = ms.loc[r.sm_name, cols].dropna(); return v.mean() if len(v) else np.nan
R["strength_other"] = R.apply(other_strength, axis=1)
R["share_npmle"] = R.floor_npmle / R.label_ms; R["share_naive"] = R.floor_naive / R.label_ms
R["npmle_vs_scale"] = R.floor_npmle / R.floor_scale - 1
qs = R.loc[R.in_scope & R.tag.isin(TNK), "strength_other"].quantile([1 / 3, 2 / 3]).to_numpy()
R["strength_bin"] = pd.cut(R.strength_other, [-np.inf, qs[0], qs[1], np.inf], labels=["weak", "mid", "strong"])
R.to_csv(os.path.join(Q3, "02_resampling/results", "stage1_rows.csv"), index=False)

say()
say("== (2) 真实药：c 类细胞抽样造成的标签噪声下限（均方尺度，主结果 = in_scope 行）==")
say("强度三分档的分界（药在其他 T/NK 细胞类型中的标签均方，按 T/NK 的 in_scope 行取三分位）: %.3f, %.3f" % tuple(qs))
S = R[R.in_scope]
say("%-20s %5s %8s %10s %10s %10s %9s %9s %10s" % ("cell type", "rows", "k2", "label_ms", "floor", "share", "naive/np", "np/scale", "unvalid."))
for ct in CT.values():
    d = S[S.cell_type == ct]
    say("%-20s %5d %8.3f %10.3f %10.4f %9.1f%% %9.2f %+8.1f%% %10d" % (ct, len(d), d.mean_k2.median(), d.label_ms.median(),
        d.floor_npmle.median(), 100 * d.share_npmle.median(), (d.floor_naive / d.floor_npmle).median(), 100 * d.npmle_vs_scale.median(),
        (~d.fast_validated).sum()))
say("   （中位数；share = floor/label_ms 的中位数；unvalid. = 快速更新未经完整重跑验证的行数）")
say()
say("按强度分档（in_scope 行；下限 floor 和 label_ms 取该档内各行的平均，share = 平均 floor / 平均 label_ms）:")
say("%-20s %-7s %5s %10s %10s %9s" % ("cell type", "bin", "rows", "label_ms", "floor", "share"))
for ct in CT.values():
    for b in ["weak", "mid", "strong"]:
        d = S[(S.cell_type == ct) & (S.strength_bin == b)]
        if len(d): say("%-20s %-7s %5d %10.3f %10.4f %8.1f%%" % (ct, b, len(d), d.label_ms.mean(), d.floor_npmle.mean(),
                       100 * d.floor_npmle.mean() / d.label_ms.mean()))
say()
O = R[~R.in_scope]
say("范围外的行（每孔细胞数 < 6 或缺孔；只列出，不进主结果）: %d 行；其 share 中位数 %.1f%%" % (len(O), 100 * O.share_npmle.median()))
log.close()
