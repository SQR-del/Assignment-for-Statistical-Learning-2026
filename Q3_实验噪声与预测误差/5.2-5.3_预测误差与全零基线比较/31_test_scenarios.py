"""31_test_scenarios.py  阶段 4：官方测试集（B/髓系 255 行）的噪声情景估计。**这是情景估计，不是下界。**
官方测试标签来自"全部样本"拟合（约 570 个样本），测试孔的细胞数据不公开；我们只有 B/髓系锚点在"训练拟合"（约 185 个样本）中的重抽样。
所以要做两步外推，都在运行前定好：

一、训练拟合 -> 全部样本拟合的换算（设计推算，各样本等权）
  对药 d 的对比 c = e_d - e_DMSO：u^2 = c^T (X^T X)^+ c；自身份额 own = sum_{i in d} a_i^2，a = X (X^T X)^+ c。
  假设残差标准差 sigma 在两次拟合中相同、细胞抽样只进入自身孔：
    t 空间信号  c_full = c_train * sqrt(u2_train / u2_full)
    t 空间噪声  k2_full = k2_train * (own_full / own_train) * (u2_train / u2_full)
    自由度     df_full = df_train + (n_full - rank_full) - (n_train - rank_train)
  全部样本拟合的设计用 NK 的全部样本表代替（孔位相同；B/髓系个别缺孔忽略）。
二、NK 上验证换算（plan 3.7）：NK 只保留 B/髓系训练集的药做训练拟合（11_fit_store.R / 15_resample.R 的 TRAINSUB），
  对其中 in_scope 的锚点行用换算预测全部样本拟合的下限，与 NK 全部样本拟合上实测的下限比较。两边用同一估计量
  （阶段 1 的 k 估计 + 分档 NPMLE 反卷积，正态形状；不做 1b 校正，校正对两边近似相同）。
  通过标准：sum(预测) / sum(实测) 在 [0.90, 1.10] 之内。同时报告不换算时的比值，说明换算有多大作用。
三、测试行的噪声：B/髓系 in_scope 锚点的 1b 校正后 k^2（bc，cal/<细胞类型>），先除以各自的 own_train/u2_train，
  再在锚点间逐基因平均，得到"典型孔"的噪声；对测试药 d 乘以 own_full(d)/u2_full(d)。测试孔细胞数未知，默认与锚点相同；
  另报告 T/NK 中"测试药孔 / 锚点孔"细胞数中位数之比作为敏感性（k^2 约与 1/N 成正比）。
四、三个信号情景（y 空间，逐基因）：
  zero      全 0；
  model     10_第一版融合 的官方测试预测（与 validate.py 的 blend 同一设置，私榜 0.752）；
  deshrunk  model x r，r = sqrt( sum max(ms_y - floor, 0) / sum ms_pred )，在协议 A 的 in_scope 行上用同一 blend 校准
            （floor = 阶段 1b 的 bc_shape；ms 为基因平均平方；30_protoA_preds.py 的输出）。
  c = f^{-1}(y; df_full)；每个基因 V = Var f(c + k Z)，Z 正态（Gauss-Hermite 40 点）。行下限 = 基因平均 V。
五、报告：MRRMSE 单位按 sqrt(行均方)（阶段 3 中集中度 kappa 中位数 0.9986）；情景 floor_ext = 下限 / 阶段 2 的细胞抽样份额
  （同细胞类型伪药 cells_of_own 的平均）。诊断：各情景下"全零预测"和"blend 预测"的期望 MRRMSE，与官方公/私榜实际分数对照
  （公/私榜各是测试行的一个子集，划分未知，故只作对照）。
用法: python3 31_test_scenarios.py [核数]
输出: Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage4_nk_check.csv, Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage4_test_rows.csv, Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage4_summary.txt
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool

from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); Q3 = os.path.join(P, "Q3_实验噪声与预测误差"); Q2C = os.path.join(P, "Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", "cache_official")
spec = importlib.util.spec_from_file_location("ce", os.path.join(Q3, "5.1a_孔内重抽样/22_calib_eval.py")); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
deb = ce.deb; G = ce.G; DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]; NC = int(sys.argv[1]) if len(sys.argv) > 1 else 32
OUT = []
def say(s=""): print(s, flush=True); OUT.append(s)


class Design:
    def __init__(self, S):
        self.S = S.reset_index(drop=True); sm = self.S.sm_name.values
        cols = [sm == d for d in sorted(set(sm))] + [self.S[c].values == v for c in ("donor_id", "plate_name", "row") for v in sorted(set(self.S[c]))]
        self.X = np.column_stack(cols).astype(float); self.drugs = sorted(set(sm)); self.sm = sm
        self.P = np.linalg.pinv(self.X.T @ self.X); self.n = len(sm); self.rank = np.linalg.matrix_rank(self.X)
    def fac(self, d):
        if d not in self.drugs: return np.nan, np.nan
        c = np.zeros(self.X.shape[1]); c[self.drugs.index(d)] = 1; c[self.drugs.index(DMSO)] = -1
        v = self.P @ c; a = self.X @ v; return float(c @ v), float((a[self.sm == d] ** 2).sum())


def load_run(run):
    d = os.path.join(Q3, "resample", run)
    comps = [c for c in open(os.path.join(d, "compounds.txt")).read().splitlines() if c]
    return dict(d=d, comps=comps, T=np.fromfile(os.path.join(d, "obs_t.f32"), "<f4").astype(float).reshape(len(comps), G),
                df=np.fromfile(os.path.join(d, "df_total.f64")), am=np.fromfile(os.path.join(d, "amean.f64")),
                rows=pd.read_csv(os.path.join(d, "rows.csv")))


def k2_of(run, ci): return np.fromfile(os.path.join(Q3, "resample", run, "r%d_t.f32" % ci), "<f4").astype(float).reshape(-1, G).var(0, ddof=1)


Sfull = pd.read_csv(os.path.join(Q2C, "NK_cells_samples.csv")); Dfull = Design(Sfull)
Btrain = set(pd.read_csv(os.path.join(Q2C, "B_cells_samples.csv")).sm_name)
Dnk_tr = Design(Sfull[Sfull.sm_name.isin(Btrain)])
dres_full = Dfull.n - Dfull.rank


# ---------------- 二、NK 验证 ----------------
TR, FU = load_run("NK_cells__trainsub"), load_run("NK_cells")
def nk_one(name):
    ci_t = TR["comps"].index(name) + 1; ci_f = FU["comps"].index(name) + 1
    u2t, owt = Dnk_tr.fac(name); u2f, owf = Dfull.fac(name)
    sc, sk = np.sqrt(u2t / u2f), np.sqrt(owf / owt * u2t / u2f)
    dfp = TR["df"] + dres_full - (Dnk_tr.n - Dnk_tr.rank)
    k2t, k2f = k2_of("NK_cells__trainsub", ci_t), k2_of("NK_cells", ci_f)
    tt, tf = TR["T"][ci_t - 1], FU["T"][ci_f - 1]
    return dict(sm_name=name, sc=sc, sk=sk, df_train=np.median(TR["df"]), df_pred=np.median(dfp), df_full=np.median(FU["df"]),
                k2_ratio=k2f.mean() / (k2t * sk ** 2).mean(), t2_ratio=(tf ** 2).mean() / ((tt * sc) ** 2).mean(),
                floor_noconv=ce.deconv(tt, np.sqrt(k2t), TR["df"], TR["am"]).mean(),
                floor_pred=ce.deconv(tt * sc, np.sqrt(k2t) * sk, dfp, TR["am"]).mean(),
                floor_meas=ce.deconv(tf, np.sqrt(k2f), FU["df"], FU["am"]).mean())
rr = TR["rows"]; names = rr[rr.in_scope & ~rr.skipped].sm_name.tolist()
with Pool(min(NC, len(names))) as p: K = pd.DataFrame(p.map(nk_one, names))
K.to_csv(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage4_nk_check.csv"), index=False)
ratio = K.floor_pred.sum() / K.floor_meas.sum(); ok = 0.90 <= ratio <= 1.10
say("== 二、NK 上验证 训练拟合 -> 全部样本拟合 的换算（%d 行 in_scope 锚点）==" % len(K))
say(K.round(3).to_string(index=False))
say("sum(预测)/sum(实测) = %.3f（标准 [0.90, 1.10]：%s）；不换算 = %.3f；逐行比值中位数 %.3f（范围 %.3f–%.3f）" % (
    ratio, "通过" if ok else "未通过", K.floor_noconv.sum() / K.floor_meas.sum(), np.median(K.floor_pred / K.floor_meas),
    (K.floor_pred / K.floor_meas).min(), (K.floor_pred / K.floor_meas).max()))


# ---------------- 三、测试行的噪声 ----------------
pseudo = pd.read_csv(os.path.join(Q3, "补充_噪声来源/results", "stage2_pseudo.csv")); cells_share = pseudo.groupby("cell_type").cells_of_own.mean()
# 2026-11-30 修正（外部复核指出）：*_kaggle_ids.csv 的 id 是 Kaggle 顺序 = 按 (cell_type, sm_name) 排序，
# 不是 data/id_map.csv 的 id（B/髓系交替）。原版按 id_map 的 id 取预测，255 行全部错配。
idm = pd.read_csv(os.path.join(P, "data", "id_map.csv")).sort_values(["cell_type", "sm_name"]).reset_index(drop=True)
idm["id"] = np.arange(len(idm))                                    # 改为 Kaggle id
pred = pd.read_csv(os.path.join(P, "results", "methods", "10_第一版融合", "10_第一版融合_kaggle_ids.csv")).set_index("id").loc[idm.id]
genes = [g for g in open(os.path.join(Q3, "resample", "B_cells", "genes.txt")).read().splitlines() if g]
pred = pred[genes].to_numpy(float)
_de = pd.read_parquet(os.path.join(P, "data", "de_train.parquet")); _nk = _de[_de.cell_type == "NK cells"].set_index("sm_name")[genes]
_nk_rms = np.sqrt((_nk ** 2).mean(1)).reindex(idm.sm_name).to_numpy()
_corr = pd.Series(np.sqrt((pred ** 2).mean(1))).corr(pd.Series(_nk_rms))
assert _corr > 0.8, "预测与 NK 强度的相关只有 %.3f，行顺序可能错了" % _corr

A = pd.read_csv(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage4_protoA_preds.csv")); A = A[A.variant == "blend"]
S3 = pd.read_csv(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage3_rows.csv")); S3 = S3[S3.in_scope & S3.floor_bc_shape.notna()]
A = A.merge(S3[["cell_type", "row", "floor_bc_shape"]], left_on=["name", "row"], right_on=["cell_type", "row"])
r_ds = np.sqrt(np.maximum(A.ms_y - A.floor_bc_shape, 0).sum() / A.ms_pred.sum())
say(); say("== 四、去收缩比例：协议 A %d 行，r = %.3f（ms_y %.3f，floor %.3f，ms_pred %.3f；不扣噪声时 %.3f）==" % (
    len(A), r_ds, A.ms_y.mean(), A.floor_bc_shape.mean(), A.ms_pred.mean(), np.sqrt(A.ms_y.sum() / A.ms_pred.sum())))

# 细胞数敏感性：T/NK 中官方测试药的孔 vs 锚点孔
anc = Btrain - set(PC) - {DMSO}; test = set(idm.sm_name); cr = []
for ct in ("NK_cells", "T_cells_CD4_", "T_cells_CD8_", "T_regulatory_cells"):
    S = pd.read_csv(os.path.join(Q2C, ct + "_samples.csv"))
    cr.append((ct, S[S.sm_name.isin(test)].n_cells.median(), S[S.sm_name.isin(anc)].n_cells.median()))
say("细胞数中位数（官方测试药孔 / 锚点孔）：" + "；".join("%s %.0f/%.0f" % c for c in cr))
cell_fac = float(np.median([b / a for _, a, b in cr]))   # k^2 ~ 1/N：测试孔若细胞更少，噪声按 锚点/测试 放大


def typical_noise(run):
    R = load_run(run); rr = R["rows"]; r = rr[rr.in_scope & ~rr.skipped]; Ss = pd.read_csv(os.path.join(Q2C, run + "_samples.csv"))
    Dtr = Design(Ss); acc = []; cd = os.path.join(Q3, "cal", run)
    for ci, nm in zip(r.ci, r.sm_name):
        k2h = k2_of(run, ci); k2P = np.fromfile(os.path.join(cd, "r%d_k2P.f64" % ci))
        k2m = [np.fromfile(os.path.join(cd, "r%d_m%d_k2hat.f64" % (ci, m))) for m in (1, 2)]
        u2, ow = Dtr.fac(nm); acc.append(k2h / ce.rho(k2h, k2P, k2m, R["am"]) / (ow / u2))
    return np.mean(acc, 0), R["df"] + dres_full - (Dtr.n - Dtr.rank), len(acc), np.median(R["df"])

NOISE = {}
for ct, run in (("B cells", "B_cells"), ("Myeloid cells", "Myeloid_cells")):
    NOISE[ct] = typical_noise(run); say("%s：%d 个锚点；典型孔 k^2/(own/u2) 均值 %.3f；df 训练 %.1f -> 全部 %.1f" % (
        ct, NOISE[ct][2], NOISE[ct][0].mean(), NOISE[ct][3], np.median(NOISE[ct][1])))


def finv(y, df):
    y = np.clip(y, -300, 300); return np.sign(y) * stats.t.isf(10.0 ** (-np.abs(y)) / 2, df)


def moments(c, k, df):
    v = deb.f(c[:, None] + k[:, None] * deb.GH_X[None, :], df[:, None]); m1 = v @ deb.GH_W; return m1, (v ** 2) @ deb.GH_W


facs = []
for i in range(len(idm)):
    u2, ow = Dfull.fac(idm.sm_name[i]); facs.append(ow / u2 if np.isfinite(u2) else np.nan)
fmed = np.nanmedian(facs)


def scen(i):
    ct = idm.cell_type[i]; base, df, _, _ = NOISE[ct]; f = facs[i] if np.isfinite(facs[i]) else fmed
    k = np.sqrt(base * f); out = dict(id=int(idm.id[i]), cell_type=ct, sm_name=idm.sm_name[i], own_over_u2=f, missing_design=not np.isfinite(facs[i]))
    for name, y in (("zero", np.zeros(G)), ("model", pred[i]), ("deshrunk", pred[i] * r_ds)):
        m1, m2 = moments(finv(y, df), k, df); V = np.maximum(m2 - m1 ** 2, 0)
        out["floor_" + name] = V.mean(); out["sig_ms_" + name] = (m1 ** 2).mean()
        out["zero_err_" + name] = np.sqrt(m2.mean())                                  # 该情景下全零预测的期望 RMSE（kappa 约 1）
        out["blend_err_" + name] = np.sqrt(((m1 - pred[i]) ** 2).mean() + V.mean())   # 该情景下 10_第一版融合 的期望 RMSE
    return out
with Pool(NC) as p: T = pd.DataFrame(p.map(scen, range(len(idm)), chunksize=2))
T.to_csv(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage4_test_rows.csv"), index=False)

say(); say("== 五、官方测试集 255 行的情景估计（MRRMSE 单位 = 各行 sqrt(均方) 的平均；不是下界）==")
say("设计表中缺孔位的测试药 %d 行（用中位数 own/u2）" % T.missing_design.sum())
rows = []
for grp, d in [("全部", T)] + list(T.groupby("cell_type")):
    r = {"范围": grp, "行": len(d)}
    for s in ("zero", "model", "deshrunk"):
        r["下限_" + s] = np.sqrt(d["floor_" + s]).mean()
        r["ext_" + s] = np.sqrt(d["floor_" + s] / d.cell_type.map(cells_share)).mean()
    rows.append(r)
say(pd.DataFrame(rows).round(3).to_string(index=False))
say("细胞数敏感性：若测试孔细胞数按 T/NK 的比例 %.2f 少于锚点，下限（均方）约乘 %.2f，MRRMSE 单位约乘 %.2f" % (1 / cell_fac, cell_fac, np.sqrt(cell_fac)))
say(); say("== 诊断：各情景下的期望 MRRMSE vs 官方实际分数（全零：公 0.666 / 私 0.902；10_第一版融合：公 0.591 / 私 0.752）==")
for s in ("zero", "model", "deshrunk"):
    say("%-9s 信号均方 %.3f；全零预测期望 %.3f；10_第一版融合 期望 %.3f" % (s, T["sig_ms_" + s].mean(), T["zero_err_" + s].mean(), T["blend_err_" + s].mean()))
open(os.path.join(Q3, "5.2-5.3_预测误差与全零基线比较/results", "stage4_summary.txt"), "w").write("\n".join(OUT) + "\n")
