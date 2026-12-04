"""q4r_run.py  修订版问题四：重跑原分析，并加入"扣除标签噪声后的特异性"（审计第四节第 1 条）。
一、基线：原 baseline_logcpm.parquet 未入库（.gitignore），且原生成步骤依赖 duckdb 与自建 normpseudobulk。
    这里用官方伪 bulk 计数（2_label_generation/cache_official，已逐数值复现 de_train）按原定义重建：
    每种细胞类型、每个供体，把该供体的 DMSO 孔计数相加 -> CPM -> log2(CPM + 1)；再对 3 个供体求平均（donor_sd 为供体间标准差）。
    格式与原文件相同（cell_type, gene, logcpm, donor_sd, n_donor）。
二、原分析原样重跑（problem4.py 的 response / assoc / permutation / pairwise / axl / robustness），
    唯一的代码改动：statsmodels 不可用时跳过 _fit_models 的 OLS 表（服务器无该包；它不属于主统计量）；figures 不跑（服务器 matplotlib 不可用）。
三、扣除噪声的特异性（新增）。spec 是"药 x 细胞交互残差"的 RMS；独立的逐行噪声进入交互残差的比例约为 (1-1/4)(1-1/140) = 0.745。
    spec_dn = sqrt(max(spec^2 - 0.745 * 噪声, 0))，噪声取问题三的逐行值：
      dn_strict  细胞抽样严格下限（阶段 1b bc_shape；偏保守，扣得偏少）
      dn_ext     加孔一级技术噪声的情景估计（floor_ext；扣得更多）
    没有逐行下限的行（某孔细胞 < 6 等）为缺失，对应的药不进入 4 细胞平衡分析；为了可比，另跑 raw_same（原 spec，同一批药）。
    每个变体都重跑 assoc 与 permutation（5000 次，三种零模型），主统计量不变。
输出: outputs/（原分析重跑），outputs/variants/<变体>/，outputs/q4r_summary.txt
"""
import os, sys, shutil, importlib.util
import numpy as np, pandas as pd
P = "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction"; Q3 = P + "/6_noise_floor"
HERE = P + "/7_target_expression"; OUT = HERE + "/outputs"
sys.argv = [sys.argv[0]]
spec_ = importlib.util.spec_from_file_location("p4", HERE + "/problem4.py"); p4 = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(p4)
p4.DATA = P + "/data"
LOG = []
def say(s=""): print(s, flush=True); LOG.append(s)

# ---- 一、基线 ----
genes = open(P + "/2_label_generation/cache_official/genes.txt").read().split("\n"); genes = [g for g in genes if g]
TAGS = {"B cells": "B_cells", "Myeloid cells": "Myeloid_cells", "NK cells": "NK_cells", "T cells CD4+": "T_cells_CD4_",
        "T cells CD8+": "T_cells_CD8_", "T regulatory cells": "T_regulatory_cells"}
rows = []
for ct, t in TAGS.items():
    S = pd.read_csv(P + "/2_label_generation/cache_official/%s_samples.csv" % t)
    M = np.fromfile(P + "/2_label_generation/cache_official/%s.i32" % t, "<i4").reshape(len(S), len(genes))
    per = []
    for dn in sorted(S.donor_id.unique()):
        j = np.flatnonzero((S.sm_name == "Dimethyl Sulfoxide").to_numpy() & (S.donor_id == dn).to_numpy())
        x = M[j].sum(0).astype(float); per.append(np.log2(x / x.sum() * 1e6 + 1))
    per = np.array(per)
    rows.append(pd.DataFrame(dict(cell_type=ct, gene=genes, logcpm=per.mean(0), donor_sd=per.std(0, ddof=1), n_donor=len(per))))
BL = pd.concat(rows, ignore_index=True); BL.to_parquet(OUT + "/baseline_logcpm.parquet", index=False)
BL.pivot(index="gene", columns="cell_type", values="logcpm")[p4.CELLS].to_csv(OUT + "/baseline_wide.csv", encoding="utf-8")
ax = BL[BL.gene == "AXL"].set_index("cell_type").logcpm.round(2).to_dict()
say("基线已重建（官方计数）：%d 基因；AXL logCPM = %s（原报告：髓系 10.51，其余 2.76–4.42）" % (len(genes), ax))

# ---- 二、原分析重跑 ----
orig = pd.read_csv(P + "/teammate_Q3Q4/original/data_analysis/target_expression/outputs/specificity.csv")
DONE = OUT + "/.orig_rerun_done"
if not os.path.exists(DONE):
    for step in ("step_response", "step_assoc", "step_permutation", "step_pairwise", "step_axl", "step_robustness"):
        say("运行 %s" % step); getattr(p4, step)()
    open(DONE, "w").write("ok\n")
else: say("原分析已重跑过（%s 存在），跳过" % DONE)
new = pd.read_csv(OUT + "/specificity.csv").merge(orig, on=["cell_type", "sm_name"], suffixes=("", "_o"))
say("specificity.csv 与原版最大差：spec %.2e，strength %.2e（%d 行）" % ((new.spec - new.spec_o).abs().max(), (new.strength - new.strength_o).abs().max(), len(new)))

# ---- 三、扣除噪声的特异性 ----
F = pd.read_csv(Q3 + "/out/stage1b_rows.csv")
RUN = {v: k for k, v in TAGS.items()}; F = F[F.run.isin(["NK_cells", "T_cells_CD4_", "T_cells_CD8_", "T_regulatory_cells"])].copy()
F["cell_type"] = F.run.map(RUN); F = F[F.in_scope & F.floor_bc_shape.notna()]
share = pd.read_csv(Q3 + "/out/stage2_pseudo.csv").groupby("cell_type").cells_of_own.mean()
F["noise_strict"] = F.floor_bc_shape; F["noise_ext"] = F.floor_bc_shape / F.cell_type.map(share)
SP = pd.read_csv(OUT + "/specificity.csv").merge(F[["cell_type", "sm_name", "noise_strict", "noise_ext"]], on=["cell_type", "sm_name"], how="left")
SP["noise_share_strict"] = 0.745 * SP.noise_strict / SP.spec ** 2; SP["noise_share_ext"] = 0.745 * SP.noise_ext / SP.spec ** 2
say("spec^2 中的噪声份额（中位数）：严格 %.2f，加孔一级噪声 %.2f；有逐行噪声的行 %d / %d" % (
    SP.noise_share_strict.median(), SP.noise_share_ext.median(), SP.noise_strict.notna().sum(), len(SP)))
VAR = {"raw_same": lambda d: d.spec.where(d.noise_strict.notna()),
       "dn_strict": lambda d: np.sqrt(np.maximum(d.spec ** 2 - 0.745 * d.noise_strict, 0)),
       "dn_ext": lambda d: np.sqrt(np.maximum(d.spec ** 2 - 0.745 * d.noise_ext, 0))}
res = []
for v, fn in VAR.items():
    vd = OUT + "/variants/" + v; os.makedirs(vd, exist_ok=True)
    for f in ("target_annotation.csv", "baseline_logcpm.parquet"): shutil.copy(OUT + "/" + f, vd + "/" + f)
    d = SP.copy(); d["spec"] = fn(d); d = d[d.spec.notna()]      # 无逐行噪声的行删去（该药随之退出 4 细胞平衡分析）
    d[["cell_type", "sm_name", "strength", "spec", "specrel", "is_max_spec"]].to_csv(vd + "/specificity.csv", index=False)
    p4.OUT = vd; say("变体 %s：spec 为 0 的行 %d" % (v, int((d.spec == 0).sum())))
    p4.step_assoc(); p4.step_permutation()
    pr = pd.read_csv(vd + "/permutation_results.csv")
    for stt in ("rho_spec", "partial_spec", "within_rho_spec", "top1"):
        r = pr[pr.stat == stt].set_index("null")
        res.append(dict(variant=v, stat=stt, obs=r.obs.iloc[0], **{"p_" + k[:2]: r.loc[k, "p_two"] for k in r.index},
                        **{"pgt_" + k[:2]: r.loc[k, "p_greater"] for k in r.index}))
p4.OUT = OUT
pr = pd.read_csv(OUT + "/permutation_results.csv")
for stt in ("rho_spec", "partial_spec", "within_rho_spec", "top1"):
    r = pr[pr.stat == stt].set_index("null")
    res.insert(0, dict(variant="raw_all（原分析重跑）", stat=stt, obs=r.obs.iloc[0], **{"p_" + k[:2]: r.loc[k, "p_two"] for k in r.index},
                       **{"pgt_" + k[:2]: r.loc[k, "p_greater"] for k in r.index}))
R = pd.DataFrame(res); R.to_csv(OUT + "/variants/summary.csv", index=False)
say(); say("== 主统计量与置换 p 值（p_ = 双侧，pgt_ = 单侧正向；N1 靶点置换，N2 表达匹配基因，N3 响应置换）==")
say(R.round(4).to_string(index=False))
open(OUT + "/q4r_summary.txt", "w").write("\n".join(LOG) + "\n")
