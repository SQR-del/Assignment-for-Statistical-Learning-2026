"""19_double_boot_eval.py  阶段 1 第 5 步：评估双重自助法（设计与事先定好的标准见 18_double_boot.R 文件头）。
  python3 19_double_boot_eval.py select     打印要跑的 (目录名, ci 列表)：全部伪药 + 按规则选出的真实药行
  python3 19_double_boot_eval.py eval [核数]  计算并写出 q3_noise/02_resampling/results/stage1_double_boot_rows.csv、q3_noise/02_resampling/results/stage1_double_boot.txt
"""
import os, sys, glob, importlib.util
import numpy as np, pandas as pd
from multiprocessing import Pool

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("deb", os.path.join(Q3, "02_resampling/16_debias.py")); deb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deb)
CT = {"NK_cells": "NK cells", "T_cells_CD4_": "T cells CD4+", "T_cells_CD8_": "T cells CD8+",
      "T_regulatory_cells": "T regulatory cells", "B_cells": "B cells", "Myeloid_cells": "Myeloid cells"}
G = 18211


def select():
    jobs = []
    for d in sorted(glob.glob(os.path.join(Q3, "resample", "*__pseudo_*"))):
        r = pd.read_csv(os.path.join(d, "rows.csv")); jobs.append((os.path.basename(d), list(r.ci)))
    R = pd.read_csv(os.path.join(Q3, "02_resampling/results", "stage1_rows.csv")); R = R[R.in_scope & R.strength_other.notna()]
    for t in CT:
        d = R[R.tag == t]
        if t in ("B_cells", "Myeloid_cells"):
            ci = list(d.nsmallest(2, "strength_other").ci) + list(d.nlargest(2, "strength_other").ci)
        else:
            ci = list(d.nsmallest(3, "strength_other").ci) + list(d.nlargest(3, "strength_other").ci) + list(d.nsmallest(3, "min_cells").ci)
        jobs.append((t, sorted(set(int(c) for c in ci))))
    for n, c in jobs: print(n, ",".join(map(str, c)))


def one(args):
    run, ci = args
    d = os.path.join(Q3, "dbl", run); rd = os.path.join(Q3, "resample", run)
    df = np.fromfile(os.path.join(rd, "df_total.f64")); am = np.fromfile(os.path.join(rd, "amean.f64"))
    rows = pd.read_csv(os.path.join(d, "rows.csv")).drop_duplicates("ci", keep="last").set_index("ci")
    r = rows.loc[ci]
    Tt = np.fromfile(os.path.join(d, "r%d_truth_t.f32" % ci), "<f4").astype(float).reshape(int(r.Btruth), G)
    v_true = deb.f(Tt, df[None, :]).var(0, ddof=1)
    out = []
    for l in range(1, int(r.L) + 1):
        tobs = np.fromfile(os.path.join(d, "r%d_l%d_obs.f32" % (ci, l)), "<f4").astype(float)
        Tb = np.fromfile(os.path.join(d, "r%d_l%d_t.f32" % (ci, l)), "<f4").astype(float).reshape(int(r.B2), G)
        k2, naive, V = deb.estimate(Tb, tobs, df, am)
        k2_true = Tt.var(0, ddof=1)
        out.append(dict(run=run, ci=ci, sm_name=r.sm_name, min_cells=int(r.min_cells), l=l, pseudo="__pseudo_" in run,
                        cell_type=CT[run.split("__pseudo_")[0]], true=v_true.mean(), naive=naive.mean(), npmle=V["npmle"].mean(),
                        scale=V["scale"].mean(), oracle=V["oracle"].mean(), k2_ratio=k2.mean() / k2_true.mean(),
                        label_ms=float(np.mean(deb.f(tobs, df) ** 2))))
    return out


def evaluate(nc):
    jobs = []
    for d in sorted(glob.glob(os.path.join(Q3, "dbl", "*"))):
        r = pd.read_csv(os.path.join(d, "rows.csv")); jobs += [(os.path.basename(d), int(c)) for c in r.ci.unique()]
    with Pool(nc) as p: res = p.map(one, jobs, chunksize=1)
    D = pd.DataFrame([x for y in res for x in y])
    for m in ("naive", "npmle", "scale", "oracle"): D["rel_" + m] = D[m] / D.true - 1
    D.to_csv(os.path.join(Q3, "02_resampling/results", "stage1_double_boot_rows.csv"), index=False)
    log = open(os.path.join(Q3, "02_resampling/results", "stage1_double_boot.txt"), "w")
    def say(s=""):
        print(s); log.write(s + "\n")
    say("双重自助法：各估计相对已知真值 V_true 的平均偏差（对行与 l 取平均）。通过标准：npmle 在 ±5% 以内。")
    say("%-20s %-6s %4s %8s %9s %9s %9s %9s %8s %6s" % ("cell type", "rows", "n", "true", "naive", "npmle", "scale", "oracle", "k2比", "PASS"))
    for (ct, ps), d in D.groupby(["cell_type", "pseudo"]):
        say("%-20s %-6s %4d %8.4f %+8.1f%% %+8.1f%% %+8.1f%% %+8.1f%% %8.3f %6s" % (ct, "伪药" if ps else "真实", d.ci.nunique() if not ps else d.run.nunique(),
            d.true.mean(), 100 * d.rel_naive.mean(), 100 * d.rel_npmle.mean(), 100 * d.rel_scale.mean(), 100 * d.rel_oracle.mean(),
            d.k2_ratio.mean(), abs(d.rel_npmle.mean()) <= 0.05))
    say("（k2比 = 二级重抽样估计的 k^2 平均 / 真值中 t 的方差平均；oracle 只对伪药有意义，真实药行仅供参考）")
    say()
    say("真实药行逐行（npmle 偏差为 L 次的平均）:")
    g = D[~D.pseudo].groupby(["cell_type", "sm_name"]).agg(min_cells=("min_cells", "first"), label_ms=("label_ms", "mean"),
            true=("true", "mean"), rel_naive=("rel_naive", "mean"), rel_npmle=("rel_npmle", "mean"), rel_scale=("rel_scale", "mean"))
    say(g.round(3).to_string())
    log.close()


if __name__ == "__main__":
    if sys.argv[1] == "select": select()
    else: evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 32)
