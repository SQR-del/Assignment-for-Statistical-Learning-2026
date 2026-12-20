"""20_diagnose.py  阶段 1b：npmle 在双重自助法中偏低 7-22%，拆解偏差来源，再改进。
事先定好的分组（在看任何拆解结果之前写定）：
  每个 (细胞类型, 伪药/真实) 组内，把 (目录名, ci) 排序后交替分配：第 0,2,4,... 个为"开发集"，第 1,3,5,... 个为"确认集"。
  拆解与改进只看开发集；改进方案定下后，只在确认集上评估一次。确认集通过标准沿用阶段 1：每种细胞类型、伪药与真实分别，
  新估计相对 V_true 的平均偏差在 ±5% 以内。
拆解链（逐基因，最后对基因平均；c_true、k_true 取 Btruth 次 plain 抽样的 t 的均值与标准差）：
  V_true                         自助法世界的真值 Var f(t)
  G_true  = Var_Z f(c_true + k_true Z)    只用"t 为正态"这一近似      -> V_true 与 G_true 之差 = 形状误差
  G_khat  = Var_Z f(c_true + k_hat Z)     再把 k 换成二级重抽样估计  -> k 估计误差
  N_ktrue = npmle(t_obs, k_true)           c 未知、反卷积，但 k 用真值 -> 反卷积误差
  N_khat  = npmle(t_obs, k_hat)            即阶段 1 的估计
用法: python3 20_diagnose.py split | diag [核数]
"""
import os, sys, glob, importlib.util
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("deb", os.path.join(Q3, "02_resampling/16_debias.py")); deb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deb)
CT = {"NK_cells": "NK cells", "T_cells_CD4_": "T cells CD4+", "T_cells_CD8_": "T cells CD8+",
      "T_regulatory_cells": "T regulatory cells", "B_cells": "B cells", "Myeloid_cells": "Myeloid cells"}
G = 18211
SPLIT = os.path.join(Q3, "02_resampling/results", "stage1b_split.csv")


def split():
    keys = []
    for d in sorted(glob.glob(os.path.join(Q3, "dbl", "*"))):
        r = pd.read_csv(os.path.join(d, "rows.csv"))
        run = os.path.basename(d)
        keys += [(run, int(c), CT[run.split("__pseudo_")[0]], "__pseudo_" in run) for c in sorted(r.ci.unique())]
    K = pd.DataFrame(keys, columns=["run", "ci", "cell_type", "pseudo"]).sort_values(["cell_type", "pseudo", "run", "ci"])
    K["set"] = K.groupby(["cell_type", "pseudo"]).cumcount().map(lambda i: "dev" if i % 2 == 0 else "conf")
    K.to_csv(SPLIT, index=False)
    print(K.groupby(["cell_type", "pseudo", "set"]).size().unstack())


def deconv(t_obs, k, df, amean, prior="npmle"):
    """与 16_debias.estimate 相同的分档反卷积，但 k 由调用者给定。"""
    V = np.zeros(len(t_obs)); dfm = float(np.median(df)); ok = k > 1e-6
    eb = np.minimum((stats.rankdata(amean) - 1) * deb.NBIN // len(t_obs), deb.NBIN - 1).astype(int)
    for e in range(deb.NBIN):
        ge = np.flatnonzero((eb == e) & ok)
        kb = np.minimum((stats.rankdata(k[ge]) - 1) * deb.NBIN // len(ge), deb.NBIN - 1).astype(int)
        for j in range(deb.NBIN):
            g = ge[kb == j]
            if len(g) == 0: continue
            tg, kg = t_obs[g], k[g]
            R = np.abs(tg).max() + 6 * kg.max() + 1
            cgrid = deb.H * np.arange(-int(np.ceil(R / deb.H)), int(np.ceil(R / deb.H)) + 1)
            kgrid = np.exp(np.linspace(np.log(kg.min() * 0.999), np.log(kg.max() * 1.001), deb.NK_GRID))
            Hk = deb.interp_k(deb.var_table(cgrid, kgrid, dfm), kgrid, kg)
            P = deb.npmle(deb.lik(tg, kg, cgrid)) if prior == "npmle" else deb.scale_mix(tg, kg, cgrid)
            V[g] = (P * Hk).sum(1)
    return V


def gauss_var(c, k, df):
    """逐基因 Var_Z f(c + kZ)，40 点 Gauss-Hermite。"""
    v = deb.f(c[:, None] + k[:, None] * deb.GH_X[None, :], df[:, None])
    m = v @ deb.GH_W; return np.maximum((v ** 2) @ deb.GH_W - m ** 2, 0)


def one(args):
    run, ci = args
    d = os.path.join(Q3, "dbl", run); rd = os.path.join(Q3, "resample", run)
    df = np.fromfile(os.path.join(rd, "df_total.f64")); am = np.fromfile(os.path.join(rd, "amean.f64"))
    r = pd.read_csv(os.path.join(d, "rows.csv")).drop_duplicates("ci", keep="last").set_index("ci").loc[ci]
    Tt = np.fromfile(os.path.join(d, "r%d_truth_t.f32" % ci), "<f4").astype(float).reshape(int(r.Btruth), G)
    Ft = deb.f(Tt, df[None, :])
    v_true = Ft.var(0, ddof=1); c_true = Tt.mean(0); k_true = Tt.std(0, ddof=1)
    sk = stats.skew(Tt, axis=0); ku = stats.kurtosis(Tt, axis=0)
    g_true = gauss_var(c_true, k_true, df)
    out = []
    for l in range(1, int(r.L) + 1):
        tobs = np.fromfile(os.path.join(d, "r%d_l%d_obs.f32" % (ci, l)), "<f4").astype(float)
        Tb = np.fromfile(os.path.join(d, "r%d_l%d_t.f32" % (ci, l)), "<f4").astype(float).reshape(int(r.B2), G)
        k_hat = Tb.std(0, ddof=1)
        out.append(dict(run=run, ci=ci, l=l, V_true=v_true.mean(), G_true=g_true.mean(),
                        G_khat=gauss_var(c_true, k_hat, df).mean(),
                        N_ktrue=deconv(tobs, k_true, df, am).mean(), N_khat=deconv(tobs, k_hat, df, am).mean(),
                        k2_ratio=(k_hat ** 2).mean() / (k_true ** 2).mean(),
                        k2_ratio_med=np.median(k_hat ** 2 / np.maximum(k_true ** 2, 1e-12)),
                        tvar_obs=tobs.var(), tvar_c=c_true.var(), mean_k2_true=(k_true ** 2).mean(),
                        skew_med=np.nanmedian(np.abs(sk)), kurt_med=np.nanmedian(ku)))
    return out


def diag(nc):
    K = pd.read_csv(SPLIT); K = K[K.set == "dev"]
    with Pool(nc) as p: res = p.map(one, list(zip(K.run, K.ci)), chunksize=1)
    D = pd.DataFrame([x for y in res for x in y]).merge(K, on=["run", "ci"])
    D.to_csv(os.path.join(Q3, "02_resampling/results", "stage1b_diag_dev.csv"), index=False)
    for c in ("G_true", "G_khat", "N_ktrue", "N_khat"): D["rel_" + c] = D[c] / D.V_true - 1
    g = D.groupby(["cell_type", "pseudo"]).agg(n=("ci", "size"), V_true=("V_true", "mean"),
          shape=("rel_G_true", "mean"), k_only=("rel_G_khat", "mean"), deconv_ktrue=("rel_N_ktrue", "mean"),
          npmle=("rel_N_khat", "mean"), k2_ratio=("k2_ratio", "mean"), k2_med=("k2_ratio_med", "mean"),
          skew=("skew_med", "mean"), kurt=("kurt_med", "mean"))
    print(g.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "split": split()
    else: diag(int(sys.argv[2]) if len(sys.argv) > 2 else 48)
