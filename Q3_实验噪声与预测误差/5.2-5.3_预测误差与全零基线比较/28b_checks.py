"""28b_checks.py  阶段 3 的补充检查（2026-11-30，按外部复核建议，事后补做）：
(a) 强行上 均值 vs 几何中位数：协议 A in_scope 行中，按其他 T/NK 细胞类型强度最强的 10 行。
    用该行 B = 100 个重抽样标签 y_b = f(t_b) 当作标签分布的样本，比较
      E D(y, 均值)、E D(y, 几何中位数 [Weiszfeld])、sqrt(E D^2(y, 均值))、0.5 E D(y, y')（不同重复两两之间）
    D 为逐行 RMSE。用于检查"MRRMSE 单位 = sqrt(均方下限)"和"半距离 = 0.7071 x sqrt(均方)"在强行上是否成立。
    注意：重抽样以观测为中心，k^2 未校正，这里只看比值。
(b) floor_ext 的另一种汇总：细胞抽样占自身噪声的比例改用"各伪药 sum(cells_bc) / sum(own)"，而不是各伪药比值的平均
    （后者会被个别低深度伪药拉低，例如 CD8+）。报告 MRRMSE 单位与"全零 MSE 低于 floor_ext"的行数。
输出: Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_checks.txt
"""
import os, importlib.util
import numpy as np, pandas as pd

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("deb", os.path.join(Q3, "5.1a_孔内重抽样/16_debias.py")); deb = importlib.util.module_from_spec(spec); spec.loader.exec_module(deb)
G = 18211; OUT = []
def say(s=""): print(s, flush=True); OUT.append(s)


def weiszfeld(Y, it=200):
    a = np.median(Y, 0)
    for _ in range(it):
        d = np.maximum(np.sqrt(((Y - a) ** 2).mean(1)), 1e-12); w = 1 / d; a2 = (w[:, None] * Y).sum(0) / w.sum()
        if np.sqrt(((a2 - a) ** 2).mean()) < 1e-9: a = a2; break
        a = a2
    return a


S = pd.read_csv(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage3_rows.csv")); S = S[S.in_scope & S.floor_bc_shape.notna()]
top = S.sort_values("strength_other", ascending=False).head(10); rec = []
for _, r in top.iterrows():
    rd = os.path.join(Q3, "resample", r.tag); df = np.fromfile(os.path.join(rd, "df_total.f64"))
    Tb = np.fromfile(os.path.join(rd, "r%d_t.f32" % int(r.ci)), "<f4").astype(float).reshape(-1, G); Y = deb.f(Tb, df[None, :])
    m = Y.mean(0); a = weiszfeld(Y); D = lambda c: np.sqrt(((Y - c) ** 2).mean(1))
    pair = [np.sqrt(((Y[i] - Y[j]) ** 2).mean()) for i in range(len(Y)) for j in range(i + 1, len(Y))]
    rec.append(dict(cell_type=r.cell_type, sm_name=r.sm_name[:28], label_rms=np.sqrt(r.label_ms), ED_mean=D(m).mean(), ED_gmed=D(a).mean(),
                    rootED2=np.sqrt((D(m) ** 2).mean()), half_pair=0.5 * np.mean(pair)))
R = pd.DataFrame(rec)
R["gmed/mean"] = R.ED_gmed / R.ED_mean; R["mean/root"] = R.ED_mean / R.rootED2; R["half/root"] = R.half_pair / R.rootED2
say("== (a) 最强 10 行：均值 vs 几何中位数（重抽样标签当作分布样本）==")
say(R.round(4).to_string(index=False))
say("E D(y,几何中位数)/E D(y,均值)：%.4f–%.4f；E D(y,均值)/sqrt(E D^2)：%.4f–%.4f；半距离/sqrt(E D^2)：%.4f–%.4f（0.7071 为理论值）" % (
    R["gmed/mean"].min(), R["gmed/mean"].max(), R["mean/root"].min(), R["mean/root"].max(), R["half/root"].min(), R["half/root"].max()))

P2 = pd.read_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo.csv"))
c_mean = P2.groupby("cell_type").cells_of_own.mean(); c_sum = P2.groupby("cell_type").apply(lambda d: d.cells_bc.sum() / d.own.sum())
say(); say("== (b) 细胞抽样占自身噪声：各伪药比值的平均 vs sum(cells)/sum(own) ==")
say(pd.DataFrame({"mean_of_ratios": c_mean, "ratio_of_sums": c_sum}).round(3).to_string())
for nm, c in (("平均（原）", c_mean), ("比值之和（新）", c_sum)):
    fe = S.floor_bc_shape / S.cell_type.map(c); d = np.sqrt(fe) * S.kappa
    by = {b: d[S.strength_bin == b].mean() for b in ("weak", "mid", "strong")}
    say("%s floor_ext：全部 %.3f，弱 %.3f，中 %.3f，强 %.3f；全零 MSE < floor_ext 的行 %d/%d" % (
        nm, d.mean(), by["weak"], by["mid"], by["strong"], (S.mse_zero < fe).sum(), len(S)))
open(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage3_checks.txt"), "w").write("\n".join(OUT) + "\n")
