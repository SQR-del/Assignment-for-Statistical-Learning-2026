"""22_calib_eval.py  阶段 1b：k^2 迭代自助法校正 + 可选的经验形状，在三重自助法中检验。
两个候选（事先定好，在开发集上二选一，再只在确认集上评估一次）：
  bc_gauss  k^2_bc = k2hat / rho_b（rho 见 21_calib.R），其余同阶段 1（正态 Z）。
  bc_shape  在 bc_gauss 基础上，每个反卷积档内的噪声形状用经验分布代替正态：把该档基因的重抽样 t 逐基因标准化
            （减均值、除标准差）后合并为 W_b；方差表用 W_b 的 200 个分位点（再标准化为均值 0、方差 1）；似然仍用正态。
            （开发阶段曾试过用 W_b 的核密度作似然：3 行上与正态似然相差 < 0.3 个百分点，故去掉以省时间。）
  选择规则：开发集上 6 种细胞类型 x {伪药, 真实} 共 12 组的平均相对偏差，取"最大绝对偏差"较小者。
  确认集通过标准：所选方案每组平均相对偏差在 ±5% 以内。
用法: python3 22_calib_eval.py tri <dev|conf> [核数]
      python3 22_calib_eval.py real [核数]   用 cal/ 的校正比，对阶段 1 的全部行重算下限，写 resample/<目录名>/floors_bc.csv
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("deb", os.path.join(Q3, "5.1a_孔内重抽样/16_debias.py")); deb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deb)
G = 18211; NB = deb.NBIN; NW = 200; UG = np.arange(-10, 10.0001, 0.02)


def bins(amean, k):
    """表达量五分位 x 档内 k 五分位，返回基因下标列表（k <= 1e-6 的基因不进任何档）。"""
    ok = k > 1e-6; eb = np.minimum((stats.rankdata(amean) - 1) * NB // len(k), NB - 1).astype(int); out = []
    for e in range(NB):
        ge = np.flatnonzero((eb == e) & ok)
        kb = np.minimum((stats.rankdata(k[ge]) - 1) * NB // len(ge), NB - 1).astype(int)
        out += [ge[kb == j] for j in range(NB)]
    return out


def rho(k2hat_base, k2P, k2hat_m, amean):
    """校正比：每档 sum mean_m k2hat_m / sum k2P；档由基底上的 k2hat 决定。返回逐基因的 rho（不在档内的为 1）。"""
    r = np.ones(len(k2P)); km = np.mean(k2hat_m, 0)
    for g in bins(amean, np.sqrt(k2hat_base)):
        if len(g): r[g] = km[g].sum() / k2P[g].sum()
    return r


def shape_of(Tb, g):
    Z = Tb[:, g]; Z = ((Z - Z.mean(0)) / Z.std(0, ddof=1)).ravel(); Z = Z[np.isfinite(Z)]
    w = np.quantile(Z, (np.arange(NW) + 0.5) / NW); w = (w - w.mean()) / w.std()
    return w, None


def var_table_w(cgrid, kgrid, df, w):
    out = np.empty((len(cgrid), len(kgrid)))
    for j, k in enumerate(kgrid):
        v = deb.f(cgrid[:, None] + k * w[None, :], df); out[:, j] = v.var(1)
    return np.maximum(out, 0)


def deconv(t_obs, k, df, amean, Tb=None):
    """与 16_debias 相同的分档 NPMLE 反卷积；给定 Tb 时用经验形状（bc_shape）。"""
    V = np.zeros(len(t_obs)); dfm = float(np.median(df))
    for g in bins(amean, k):
        if len(g) == 0: continue
        tg, kg = t_obs[g], k[g]
        R = np.abs(tg).max() + 8 * kg.max() + 1
        cgrid = deb.H * np.arange(-int(np.ceil(R / deb.H)), int(np.ceil(R / deb.H)) + 1)
        kgrid = np.exp(np.linspace(np.log(kg.min() * 0.999), np.log(kg.max() * 1.001), deb.NK_GRID))
        if Tb is None:
            Hk = deb.interp_k(deb.var_table(cgrid, kgrid, dfm), kgrid, kg); L = deb.lik(tg, kg, cgrid)
        else:
            w, _ = shape_of(Tb, g)
            Hk = deb.interp_k(var_table_w(cgrid, kgrid, dfm, w), kgrid, kg); L = deb.lik(tg, kg, cgrid)
        V[g] = (deb.npmle(L) * Hk).sum(1)
    return V


def gauss_var(c, k, df):
    v = deb.f(c[:, None] + k[:, None] * deb.GH_X[None, :], df[:, None]); m = v @ deb.GH_W
    return np.maximum((v ** 2) @ deb.GH_W - m ** 2, 0)


def one_tri(args):
    run, ci = args
    d = os.path.join(Q3, "dbl", run); rd = os.path.join(Q3, "resample", run); td = os.path.join(Q3, "tri", run)
    df = np.fromfile(os.path.join(rd, "df_total.f64")); am = np.fromfile(os.path.join(rd, "amean.f64"))
    r = pd.read_csv(os.path.join(d, "rows.csv")).drop_duplicates("ci", keep="last").set_index("ci").loc[ci]
    Tt = np.fromfile(os.path.join(d, "r%d_truth_t.f32" % ci), "<f4").astype(float).reshape(int(r.Btruth), G)
    v_true = deb.f(Tt, df[None, :]).var(0, ddof=1); k2_true = Tt.var(0, ddof=1)
    out = []
    for l in (1, 2):
        tobs = np.fromfile(os.path.join(d, "r%d_l%d_obs.f32" % (ci, l)), "<f4").astype(float)
        Tb = np.fromfile(os.path.join(d, "r%d_l%d_t.f32" % (ci, l)), "<f4").astype(float).reshape(int(r.B2), G)
        k2h = Tb.var(0, ddof=1)
        k2P = np.fromfile(os.path.join(td, "r%d_l%d_k2P.f64" % (ci, l)))
        k2m = [np.fromfile(os.path.join(td, "r%d_l%d_m%d_k2hat.f64" % (ci, l, m))) for m in (1, 2)]
        rh = rho(k2h, k2P, k2m, am); k2bc = k2h / rh
        out.append(dict(run=run, ci=ci, l=l, V_true=v_true.mean(),
                        khat_gauss=deconv(tobs, np.sqrt(k2h), df, am).mean(),
                        bc_gauss=deconv(tobs, np.sqrt(k2bc), df, am).mean(),
                        bc_shape=deconv(tobs, np.sqrt(k2bc), df, am, Tb).mean(),
                        ktrue_shape=deconv(tobs, np.sqrt(k2_true), df, am, Tb).mean(),
                        k2h_ratio=k2h.mean() / k2_true.mean(), k2bc_ratio=k2bc.mean() / k2_true.mean(),
                        rho_mean=k2m[0].mean() / k2P.mean() * 0.5 + k2m[1].mean() / k2P.mean() * 0.5))
    return out


def tri(which, nc):
    K = pd.read_csv(os.path.join(Q3, "5.1a_孔内重抽样/results", "stage1b_split.csv")); K = K[K.set == which]
    with Pool(nc) as p: res = p.map(one_tri, list(zip(K.run, K.ci)), chunksize=1)
    D = pd.DataFrame([x for y in res for x in y]).merge(K, on=["run", "ci"])
    M = ["khat_gauss", "bc_gauss", "bc_shape", "ktrue_shape"]
    for m in M: D["rel_" + m] = D[m] / D.V_true - 1
    D.to_csv(os.path.join(Q3, "5.1a_孔内重抽样/results", "stage1b_tri_%s.csv" % which), index=False)
    g = D.groupby(["cell_type", "pseudo"]).agg(n=("ci", "size"), **{m: ("rel_" + m, "mean") for m in M},
                                               k2h=("k2h_ratio", "mean"), k2bc=("k2bc_ratio", "mean"), rho=("rho_mean", "mean"))
    lines = ["三重自助法（%s 集）：各估计相对 V_true 的平均偏差；k2h/k2bc = 校正前/后 k^2 均值与真值之比" % which, g.round(3).to_string()]
    for m in M[:3]:
        lines.append("%-11s 最大|偏差| %.3f；12 组平均 %+.3f；|偏差|<=5%% 的组数 %d/12" % (m, g[m].abs().max(), g[m].mean(), (g[m].abs() <= 0.05).sum()))
    s = "\n".join(lines); print(s); open(os.path.join(Q3, "5.1a_孔内重抽样/results", "stage1b_tri_%s.txt" % which), "w").write(s + "\n")


def one_real(args):
    run, ci, t_obs = args
    rd = os.path.join(Q3, "resample", run); cd = os.path.join(Q3, "cal", run)
    df = np.fromfile(os.path.join(rd, "df_total.f64")); am = np.fromfile(os.path.join(rd, "amean.f64"))
    Tb = np.fromfile(os.path.join(rd, "r%d_t.f32" % ci), "<f4").astype(float).reshape(-1, G); k2h = Tb.var(0, ddof=1)
    k2P = np.fromfile(os.path.join(cd, "r%d_k2P.f64" % ci))
    k2m = [np.fromfile(os.path.join(cd, "r%d_m%d_k2hat.f64" % (ci, m))) for m in (1, 2)]
    k2bc = k2h / rho(k2h, k2P, k2m, am)
    return dict(run=run, ci=ci, rho_mean=k2h.mean() / k2bc.mean(), floor_bc_gauss=deconv(t_obs, np.sqrt(k2bc), df, am).mean(),
                floor_bc_shape=deconv(t_obs, np.sqrt(k2bc), df, am, Tb).mean())


def save_stage1b(corrected):
    # Only actual observed combinations enter the downstream Q3/Q4 row table.
    out = Path(__file__).resolve().parent / "results"
    rows = pd.read_csv(out / "stage1_rows.csv")
    cols = ["run", "ci", "floor_bc_shape", "floor_bc_gauss", "rho_mean"]
    merged = rows.merge(corrected[cols], on=["run", "ci"], how="left", validate="one_to_one")
    if merged[cols[2:]].isna().any().any():
        raise ValueError("Missing calibration results. Check resample/ and cal_jobs.txt.")
    merged.to_csv(out / "stage1b_rows.csv", index=False)


def real(nc):
    import glob
    jobs = []
    for d in sorted(glob.glob(os.path.join(Q3, "resample", "*"))):
        run = os.path.basename(d); fl = pd.read_csv(os.path.join(d, "floors.csv"))
        comps = [c for c in open(os.path.join(d, "compounds.txt")).read().splitlines() if c]
        T = np.fromfile(os.path.join(d, "obs_t.f32"), "<f4").astype(float).reshape(len(comps), G)
        jobs += [(run, int(c), T[int(c) - 1]) for c in fl.ci]
    with Pool(nc) as p: res = p.map(one_real, jobs, chunksize=1)
    R = pd.DataFrame(res)
    for run, d in R.groupby("run"):
        fl = pd.read_csv(os.path.join(Q3, "resample", run, "floors.csv")).merge(d.drop(columns="run"), on="ci")
        fl.to_csv(os.path.join(Q3, "resample", run, "floors_bc.csv"), index=False)
    save_stage1b(R)
    print("rows", len(R))


if __name__ == "__main__":
    if sys.argv[1] == "tri": tri(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32)
    elif sys.argv[1] == "real": real(int(sys.argv[2]) if len(sys.argv) > 2 else 32)
