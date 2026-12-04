"""16_debias.py  阶段 1 第 2 步：把细胞级重抽样换算成标签尺度上的噪声下限，并去掉"以观测值为中心"带来的偏差。

记号（逐行、逐基因）：
  t     官方 t；在"除药 d 的 c 类细胞以外一切固定"（集合 F）的条件下，t = c + k*Z，c = E[t | F]，k^2 = 细胞抽样造成的方差。
  f(t)  标签 = sign(t) * (-log10 2P(T_df > |t|))。
  要估计的下限：V = Var[f(t) | F] = Var_Z f(c + kZ)，逐基因；行的下限 = 全部基因上 V 的平均（均方尺度）。

三种估计：
  naive   重抽样的标签方差 Var_b f(t*_b)。重抽样以观测 t（= c + k*Z0）为中心，而 f 非线性，所以它估计的是 Var_Z f(c + kZ0 + kZ)，
          有偏（第二轮复核中已核实：零信号时偏高 21-51%）。
  npmle   k^2 取重抽样在 t 尺度上的方差（t 尺度上近似线性，中心移动不影响方差）；以 k 为已知噪声，对观测 t 做反卷积，
          c 的先验用格点上的非参数最大似然（Kiefer-Wolfowitz NPMLE，EM 求解）；然后 V = E_后验[ Var_Z f(c + kZ) ]
          （对后验积分，不代入后验均值，否则凸性偏差反向）。
  scale   同上，但先验为以 0 为中心的正态尺度混合（ashr 的 "normal" 先验的同一形式，自己实现，因为服务器上没有 ashr）。
反卷积按行、按基因表达量（平均 log-CPM）五分位、档内再按 k 五分位，共 25 档分别做。按 k 分档是在零信号模拟上发现的：
  c 的方差（其他来源的噪声）随 k 变化（k^2 大则 1-k^2 小），先验与 k 不独立时只按表达量分档会偏高约 4.5%；按 k 再分档后偏差 < 1%
  （模拟见 logs/t16.py；这一改动在看真实数据结果之前做出）。k 极小（< 1e-6，所有孔计数恒定）的基因 V = 0，不参与反卷积。
Var_Z f(c + kZ) 用 40 点 Gauss-Hermite 积分，在 (c 格点, k 格点) 上制表后按 log k 线性插值；df 取该行 df_total 的中位数。

伪药检验（事先定好的标准）：伪药的信号为 0，c 近似为 N(0, v_c)，v_c = Var(t_obs) - mean(k^2)（逐档）。由此得到"已知真值"
  V_oracle = E_{c~N(0,v_c)} Var_Z f(c + kZ)。通过标准：每种细胞类型 16 个伪药上，npmle 与 scale 的行平均下限
  相对 oracle 的偏差的平均值都在 ±5% 以内。naive 预期偏高。

用法: python3 16_debias.py <resample 下的目录名> [核数]
输出: 该目录下 floors.csv（每行一条）、floor_npmle.f32（行 x 基因的 V，按 floors.csv 顺序）
"""
import os, sys, time
import numpy as np, pandas as pd
from scipy import stats, special
from multiprocessing import Pool
from types import SimpleNamespace

Q3 = "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
LN10, LN2 = np.log(10.0), np.log(2.0)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40); GH_W = GH_W / GH_W.sum()
NBIN, H, NK_GRID, EM_ITERS = 5, 0.05, 48, 500


def f(t, df):
    t, df = np.broadcast_arrays(np.asarray(t, float), np.asarray(df, float))
    lt = stats.t.logsf(np.abs(t), df)
    bad = ~np.isfinite(lt)
    if bad.any():   # scipy 在 |t| 很大时下溢为 -inf；R 的 pt(log.p=TRUE) 仍精确。用 I_x(a,1/2) 在 x->0 的展开（t>=300 时与 R 相差 < 1e-7）
        a = df[bad] / 2; x = df[bad] / (df[bad] + t[bad] ** 2)
        lt = lt.copy(); lt[bad] = (np.log(0.5) + a * np.log(x) + 0.5 * np.log1p(-x) - np.log(a) - special.betaln(a, 0.5)
                                   + np.log1p((a + 0.5) / (a + 1) * x))
    return np.sign(t) * (-(lt + LN2) / LN10)


def var_table(cgrid, kgrid, df):
    """Var_Z f(c + kZ)，返回 (len(cgrid), len(kgrid))。"""
    out = np.empty((len(cgrid), len(kgrid)))
    for j, k in enumerate(kgrid):
        v = f(cgrid[:, None] + k * GH_X[None, :], df)
        m = v @ GH_W; out[:, j] = (v ** 2) @ GH_W - m ** 2
    return np.maximum(out, 0)


def interp_k(tab, kgrid, k):
    """对每个基因按 log k 在表中插值：tab (J, nK) -> (n, J)。"""
    lk, lg = np.log(k), np.log(kgrid)
    i = np.clip(np.searchsorted(lg, lk) - 1, 0, len(lg) - 2); w = (lk - lg[i]) / (lg[i + 1] - lg[i])
    return tab[:, i].T * (1 - w)[:, None] + tab[:, i + 1].T * w[:, None]


def lik(t, k, cgrid):
    z = (t[:, None] - cgrid[None, :]) / k[:, None]
    L = -0.5 * z ** 2
    return np.exp(L - L.max(1, keepdims=True))  # 每个基因的常数因子不影响后验与 EM


def npmle(L):
    pi = np.full(L.shape[1], 1.0 / L.shape[1])
    for _ in range(EM_ITERS):
        P = L * pi; P /= P.sum(1, keepdims=True); pi = P.mean(0)
    P = L * pi; return P / P.sum(1, keepdims=True)


def discretize_normal(cgrid, sd):
    """N(0, sd^2) 落在各格点（区间宽 H）上的概率；sd 极小时为 0 点上的点质量。"""
    e = np.concatenate([cgrid - H / 2, [cgrid[-1] + H / 2]])
    p = np.diff(stats.norm.cdf(e[None, :] / np.maximum(sd, 1e-12)[:, None]), axis=1)
    return p / p.sum(1, keepdims=True)


def scale_mix(t, k, cgrid):
    s = np.concatenate([[0.0], np.exp(np.linspace(np.log(0.05 * k.min()), np.log(2 * max(np.abs(t).max(), 1)), 24))])
    D = stats.norm.pdf(t[:, None], 0, np.sqrt(s[None, :] ** 2 + k[:, None] ** 2))
    pi = np.full(len(s), 1.0 / len(s))
    for _ in range(EM_ITERS):
        P = D * pi; P /= P.sum(1, keepdims=True); pi = P.mean(0)
    g = pi @ discretize_normal(cgrid, s)
    P = lik(t, k, cgrid) * g; return P / P.sum(1, keepdims=True)


def estimate(Tb, t_obs, df, amean):
    """一行的全部估计：Tb (B, G) 为以观测为中心的重抽样 t，t_obs (G,) 为观测 t。返回 k2, naive, V（npmle/scale/oracle）。"""
    G = len(t_obs)
    k2 = Tb.var(0, ddof=1); k = np.sqrt(k2)
    naive = f(Tb, df[None, :]).var(0, ddof=1)
    dfm = float(np.median(df))
    ok = k > 1e-6
    V = {m: np.zeros(G) for m in ("npmle", "scale", "oracle")}
    eb = np.minimum((stats.rankdata(amean) - 1) * NBIN // G, NBIN - 1).astype(int)
    groups = []
    for e in range(NBIN):                                   # 表达量档内再按 k 五分位分档（c 的方差随 k 变化，见文件头）
        ge = np.flatnonzero((eb == e) & ok)
        kb = np.minimum((stats.rankdata(k[ge]) - 1) * NBIN // len(ge), NBIN - 1).astype(int)
        groups += [ge[kb == j] for j in range(NBIN)]
    for g in groups:
        if len(g) == 0: continue
        tg, kg = t_obs[g], k[g]
        R = np.abs(tg).max() + 6 * kg.max() + 1
        cgrid = H * np.arange(-int(np.ceil(R / H)), int(np.ceil(R / H)) + 1)
        kgrid = np.exp(np.linspace(np.log(kg.min() * 0.999), np.log(kg.max() * 1.001), NK_GRID))
        Hk = interp_k(var_table(cgrid, kgrid, dfm), kgrid, kg)          # (n, J)
        L = lik(tg, kg, cgrid)
        V["npmle"][g] = (npmle(L) * Hk).sum(1)
        V["scale"][g] = (scale_mix(tg, kg, cgrid) * Hk).sum(1)
        vc = max(tg.var() - k2[g].mean(), 0.0)
        V["oracle"][g] = (Hk * discretize_normal(cgrid, np.array([np.sqrt(vc)]))[0][None, :]).sum(1)
    return k2, naive, V


def one_row(args):
    d, r, t_obs, df, amean, G = args
    Tb = np.fromfile(os.path.join(d, "r%d_t.f32" % r.ci), "<f4").astype(np.float64).reshape(int(r.B), G)
    k2, naive, V = estimate(Tb, t_obs, df, amean)
    shift = Tb.mean(0) - t_obs
    rec = dict(ci=int(r.ci), sm_name=r.sm_name, in_scope=bool(r.in_scope), min_cells=int(r.min_cells),
               fast_validated=bool(r.fast_validated), B=int(r.B),
               label_ms=float(np.mean(f(t_obs, df) ** 2)), t_ms=float(np.mean(t_obs ** 2)), mean_k2=float(k2.mean()),
               k2_le_1_frac=float(np.mean(k2 <= 1)), shift_ms=float(np.mean(shift ** 2)),
               floor_naive=float(naive.mean()), floor_npmle=float(V["npmle"].mean()), floor_scale=float(V["scale"].mean()),
               oracle_null=float(V["oracle"].mean()),
               mc_se_naive=float(naive.std() * np.sqrt(2.0 / (r.B - 1)) / np.sqrt(G)))
    return rec, V["npmle"].astype(np.float32)


if __name__ == "__main__":
    t0 = time.time()
    d = os.path.join(Q3, "resample", sys.argv[1]); nc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rows = pd.read_csv(os.path.join(d, "rows.csv")); rows = rows[~rows.skipped].reset_index(drop=True)
    genes = open(os.path.join(d, "genes.txt")).read().split("\n"); G = len([g for g in genes if g])
    comps = [c for c in open(os.path.join(d, "compounds.txt")).read().split("\n") if c]
    T = np.fromfile(os.path.join(d, "obs_t.f32"), "<f4").astype(np.float64).reshape(len(comps), G)
    df = np.fromfile(os.path.join(d, "df_total.f64")); amean = np.fromfile(os.path.join(d, "amean.f64"))
    jobs = [(d, SimpleNamespace(**r), T[int(r["ci"]) - 1], df, amean, G) for r in rows.to_dict("records")]
    with Pool(nc) as p: res = p.map(one_row, jobs, chunksize=1)
    out = pd.DataFrame([x[0] for x in res]); out.insert(0, "run", sys.argv[1])
    out.to_csv(os.path.join(d, "floors.csv"), index=False)
    np.stack([x[1] for x in res]).tofile(os.path.join(d, "floor_npmle.f32"))
    print("%s: rows %d  [%.0fs]" % (sys.argv[1], len(out), time.time() - t0))
    print(out[["sm_name", "in_scope", "min_cells", "label_ms", "mean_k2", "floor_naive", "floor_npmle", "floor_scale", "oracle_null"]]
          .describe().round(4).to_string())
