"""29_v1w_vs_floor.py  新组合带来的不确定性：在 V1（B / 髓系锚点留一法）上比较模型误差与两种噪声量。

V1w = 在 T/NK 中较弱的锚点（低于官方测试药的 90% 分位，定义见 00_数据探索与内部验证/2_如何在训练数据中检验泛化/harness.py），12 种药 x 2 种细胞，
      正好都有严格下限（Q3_实验噪声与预测误差/5.1a_孔内重抽样/results/stage1b_rows.csv）和零信号噪声水平（队友修订版 floor_by_row.csv）。
输入：问题一 15 号与 00 号模型的 rows.csv，以及 00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/补充模型逐行误差.csv 中的 03 列（proto == V1）
      Q3_实验噪声与预测误差/5.1a_孔内重抽样/results/stage1b_rows.csv（floor_bc_shape）
      5.1b_对照孔重分组/results/floor_by_row.csv（floor_revised）
输出：Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_v1w.txt、Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_v1w_rows.csv
说明：严格下限在这里直接把均方下限开方，没有乘集中度系数 kappa（kappa 约 0.999，影响可忽略）。
用法：python3 29_v1w_vs_floor.py（2026-12-04 首次计算；放到服务器 Q3_实验噪声与预测误差/ 下运行）
"""
import glob
import numpy as np
import pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q3 = P + "/Q3_实验噪声与预测误差"
de = pd.read_parquet(P + "/data/de_train.parquet")


def load(m):
    if m == "03_其他细胞中同药均值":
        R = pd.read_csv(Path(P) / "00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/补充模型逐行误差.csv").rename(columns={m: "err"})
    else:
        R = pd.read_csv(glob.glob("%s/Q1_跨细胞预测模型/模型/*/%s/rows.csv" % (P, m))[0])
    R = R[R.proto == "V1"][["name", "row", "err"]]
    return R.rename(columns={"err": m})


V = load("15_融合模型").merge(load("00_全零预测"), on=["name", "row"]).merge(load("03_其他细胞中同药均值"), on=["name", "row"])
V["cell_type"] = de.cell_type.values[V.row.values]
V["sm_name"] = de.sm_name.values[V.row.values]
assert (V.name.str.split("|").str[0] == V.cell_type).all() and (V.name.str.split("|").str[1] == V.sm_name).all()
V["v1w"] = V.name.str.endswith("|weak")

S1 = pd.read_csv(Q3 + "/5.1a_孔内重抽样/results/stage1b_rows.csv")
S1 = S1[S1.cell_type.isin(["B cells", "Myeloid cells"])][["cell_type", "sm_name", "strength_bin", "floor_bc_shape"]]
FR = pd.read_csv(Q3 + "/5.1b_对照孔重分组/results/floor_by_row.csv")
FR = FR[FR.cell_type.isin(["B cells", "Myeloid cells"])][["cell_type", "sm_name", "floor_revised"]]
V = V.merge(S1, on=["cell_type", "sm_name"], how="left").merge(FR, on=["cell_type", "sm_name"], how="left")
V["strict"] = np.sqrt(V.floor_bc_shape)
V = V.rename(columns={"15_融合模型": "blend_v2", "00_全零预测": "zero", "03_其他细胞中同药均值": "cmean",
                      "floor_revised": "zs_level", "strength_bin": "bin_TNK"})
C = ["strict", "zs_level", "zero", "cmean", "blend_v2"]
V.drop(columns=["name"]).to_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_v1w_rows.csv", index=False)

out = []
say = lambda s="": out.append(s)
W = V[V.v1w]
assert W.strict.notna().all() and W.zs_level.notna().all()
say("V1w：%d 行（%d 种药 x 2 种细胞），MRRMSE 单位；gap = blend_v2 - zs_level" % (len(W), W.sm_name.nunique()))
say("== 按目标细胞 ==")
g = W.groupby("cell_type")[C].mean()
g["gap"] = g.blend_v2 - g.zs_level
say(g.round(3).to_string())
say("两种细胞的平均（= harness 的 V1w 口径）：" + "  ".join("%s %.3f" % (c, W.groupby("cell_type")[c].mean().mean()) for c in C))
say("== 按药在 T/NK 中的强度（与协议 A 同一分档，各行合并）==")
g = W.groupby("bin_TNK")[C].mean()
g.insert(0, "rows", W.groupby("bin_TNK").size())
g["gap"] = g.blend_v2 - g.zs_level
say(g.round(3).to_string())
say("blend_v2 低于：全零 %d 行；零信号噪声水平 %d 行；严格下限 %d 行（共 %d 行）" % (
    (W.blend_v2 < W.zero).sum(), (W.blend_v2 < W.zs_level).sum(), (W.blend_v2 < W.strict).sum(), len(W)))
say("== 逐行（v1w = False 的是 3 种极强的毒性药，没有严格下限）==")
say(V.sort_values(["cell_type", "v1w", "zero"])[["cell_type", "sm_name", "v1w", "bin_TNK"] + C].round(3).to_string(index=False))
open(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_v1w.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
