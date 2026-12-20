"""28_floor_vs_models.py  阶段 3：噪声下限 vs 各模型在协议 A 上的逐行误差。比较方式在运行前写定：
行      协议 A 的查询行（每种 T/NK 细胞类型中属于官方测试化合物的行；00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/rows.csv），只取 in_scope 行；
        强度分档沿用阶段 1（药在其他 T/NK 细胞类型中的标签均方，三分位）。
模型    zero（全零，MSE = 标签均方）、krr_v1、krr_v2、base_I2、blend（validate.py 的逐行 RMSE）。
均方尺度 share = sum(下限) / sum(模型 MSE)，下限 = 阶段 1b 的 bc_shape（细胞抽样，保守，确认集上平均偏低约 8%）；
        room = 模型 MSE - 下限：可改进部分的上界（下限偏低，所以 room 偏大，是"至多"）。
MRRMSE  逐行 D_floor = sqrt(下限) x 集中度系数 kappa；kappa = mean_b D_b / sqrt(mean_b D_b^2)，D_b 为重复样本标签与其均值的逐行 RMSE。
        另给不依赖分布假设的半距离保底 0.707 x sqrt(下限) x kappa（三角不等式：E D(y,a) >= E D(y,y')/2）。
情景    floor_ext = 下限 / 阶段 2 中"细胞抽样占自身 3 孔噪声"的比例（同细胞类型伪药的平均）：加上孔一级技术噪声后的估计，不是下界。
注意    validate.py 的模型输入锚点用的是全部样本拟合的标签，与严格下限要求的"只用训练样本"有 O(1/570) 的依赖（阶段 0 第 6 节）；未重跑模型。
输出: Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_rows.csv, Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_summary.txt
"""
import os, sys
import numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); Q3 = P + "/Q3_实验噪声与预测误差"
sys.path.insert(0, P + "/Q1_跨细胞预测模型/src"); sys.path.insert(0, Q3)
from common import Table
import importlib.util
spec = importlib.util.spec_from_file_location("deb", os.path.join(Q3, "5.1a_孔内重抽样/16_debias.py")); deb = importlib.util.module_from_spec(spec); spec.loader.exec_module(deb)
TAG = {"NK cells": "NK_cells", "T cells CD4+": "T_cells_CD4_", "T cells CD8+": "T_cells_CD8_", "T regulatory cells": "T_regulatory_cells"}
MODELS = ["zero", "krr_v1", "krr_v2", "base_I2", "blend"]
tab = Table(); G = tab.G
V = pd.read_csv(P + "/00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/rows.csv"); V = V[V.proto == "A"]
V["cell_type"] = V.name; V["sm_name"] = [tab.comps[tab.d_row[i]] for i in V.row]
assert all(tab.cells[tab.c_row[i]] == c for i, c in zip(V.row, V.cell_type))
E = V.pivot_table(index=["cell_type", "sm_name", "row"], columns="variant", values="err").reset_index()
E["zero"] = [np.sqrt(np.mean(tab.Y[i] ** 2)) for i in E.row]
F = pd.read_csv(Q3 + "/5.1a_孔内重抽样/results/stage1b_rows.csv")
E["tag"] = E.cell_type.map(TAG)
E = E.merge(F[["tag", "sm_name", "ci", "in_scope", "label_ms", "floor_bc_shape", "floor_npmle", "strength_other", "strength_bin", "min_cells"]],
            on=["tag", "sm_name"], how="left")
h = E.label_ms.notna(); assert np.allclose(E.zero[h] ** 2, E.label_ms[h], rtol=1e-4), "label_ms 与 de_train 不一致"
print("协议 A 查询行 %d，其中没有下限（某孔只有 1 个细胞）%d 行" % (len(E), (~h).sum()))
cells_of_own = pd.read_csv(Q3 + "/5.1b_对照孔重分组/results/stage2_pseudo.csv").groupby("cell_type").cells_of_own.mean()


def kappa(tag, ci):
    d = os.path.join(Q3, "resample", tag); df = np.fromfile(d + "/df_total.f64")
    Tb = np.fromfile(d + "/r%d_t.f32" % ci, "<f4").astype(float).reshape(-1, G); Y = deb.f(Tb, df[None, :]); Y -= Y.mean(0)
    D = np.sqrt((Y ** 2).mean(1)); return D.mean() / np.sqrt((D ** 2).mean())


E = E[E.in_scope == True].copy()
E["kappa"] = [kappa(t, int(c)) for t, c in zip(E.tag, E.ci)]
E["floor"] = E.floor_bc_shape; E["floor_ext"] = E.floor / E.cell_type.map(cells_of_own)
E["D_floor"] = np.sqrt(E.floor) * E.kappa; E["D_half"] = 0.7071 * E.D_floor; E["D_ext"] = np.sqrt(E.floor_ext) * E.kappa
for m in MODELS: E["mse_" + m] = E[m] ** 2
E.to_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_rows.csv", index=False)

out = []
def say(x=""): print(x); out.append(x)
say("协议 A 查询行（in_scope）上的噪声下限与模型误差。kappa（集中度系数）中位数 %.4f，范围 %.4f-%.4f" % (E.kappa.median(), E.kappa.min(), E.kappa.max()))
say("每行 18,211 个基因，D 高度集中，MRRMSE 单位的下限几乎就是 sqrt(均方下限)。")
say()
say("== 均方尺度：share = sum(下限)/sum(模型 MSE)；括号内为情景 floor_ext（加孔一级技术噪声，不是下界）==")
def block(d):
    r = {"rows": len(d)}
    for m in MODELS: r[m] = "%.0f%% (%.0f%%)" % (100 * d.floor.sum() / d["mse_" + m].sum(), 100 * d.floor_ext.sum() / d["mse_" + m].sum())
    return pd.Series(r)
T1 = E.groupby("cell_type").apply(block); T1.loc["全部"] = block(E); say(T1.to_string())
say()
say("按强度分档（4 种细胞类型合并）")
T2 = E.groupby("strength_bin", observed=True).apply(block); say(T2.to_string())
say()
say("== MRRMSE 单位（逐行 RMSE 的平均）==")
def mr(d):
    r = {"rows": len(d), "floor": d.D_floor.mean(), "half_bound": d.D_half.mean(), "floor_ext": d.D_ext.mean()}
    for m in MODELS: r[m] = d[m].mean()
    return pd.Series(r)
T3 = E.groupby("cell_type").apply(mr); T3.loc["全部（行平均）"] = mr(E); say(T3.round(3).to_string())
say()
T4 = E.groupby("strength_bin", observed=True).apply(mr); say(T4.round(3).to_string())
say()
say("== 可改进部分的上界：room = 模型 MSE - 下限（行平均）；以及模型 MSE 低于下限的行数（期望意义上的下界，单行可偶然低于）==")
for m in MODELS:
    say("%-8s room 平均 %.3f（MSE %.3f，下限 %.3f）；MSE < 下限 的行 %d/%d；MSE < floor_ext 的行 %d" % (
        m, (E["mse_" + m] - E.floor).mean(), E["mse_" + m].mean(), E.floor.mean(), (E["mse_" + m] < E.floor).sum(), len(E), (E["mse_" + m] < E.floor_ext).sum()))
open(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_summary.txt", "w").write("\n".join(out) + "\n")
