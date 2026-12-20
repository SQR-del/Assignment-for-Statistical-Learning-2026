"""plot_q4.py  问题四的三张图（2026-12-04）。
用法：python plot_q4.py [问题四目录]（默认是本脚本的上一级目录）
输入：6.1_靶点相对表达与响应特异性/outputs/assoc_table_max.csv、6.2_作用方式与跨细胞响应模式/out/pairs_all.csv、6.2_作用方式与跨细胞响应模式/out/anchor_specific_cos.csv
输出：figures/q4_fig1_expression_vs_specificity.png、figures/q4_fig2_mechanism_similarity.png、figures/q4_fig3_axl_myeloid.png
需要 matplotlib 和中文字体：脚本用"Microsoft YaHei"，其他系统改成本机已有的中文字体即可。
配色：强调用蓝 #257de0，背景用灰 #8c8c8c（对白底对比度约 3.4:1）；文字用深灰，不用数据颜色。
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(D, "补充图"); os.makedirs(FIG, exist_ok=True)
BLUE, GRAY = "#257de0", "#8c8c8c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "savefig.dpi": 200, "savefig.facecolor": "white"})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8, linestyle="-"); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def heading(ax, title, sub):
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 34), textcoords="offset points",
                fontsize=12.5, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 12), textcoords="offset points",
                fontsize=9.3, color=INK2, ha="left", va="bottom")


def srho(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


# ---------------- 图 1：靶点表达 vs 细胞特异性 ----------------
A = pd.read_csv(os.path.join(D, "6.1_靶点相对表达与响应特异性", "outputs", "assoc_table_max.csv"))
x, y = A.Z.to_numpy(float), A.spec.to_numpy(float)
rho = srho(x, y)
drugs = A.sm_name.unique(); idx = {d: np.flatnonzero(A.sm_name.to_numpy() == d) for d in drugs}
rng = np.random.default_rng(0)
bs = [srho(x[ii], y[ii]) for ii in (np.concatenate([idx[d] for d in rng.choice(drugs, len(drugs))]) for _ in range(2000))]
lo, hi = np.percentile(bs, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.scatter(x, y, s=26, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.6)
ax.set_yscale("log"); ax.minorticks_off()
ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8, 16) if y.min() * 0.7 <= t <= y.max() * 1.3]
ax.set_yticks(ticks); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
ax.set_xlabel("靶点的相对表达量（与另外 3 种细胞相比，标准化后）")
ax.set_ylabel("药在这种细胞里的反应有多特别（对数刻度）")
style(ax, "both")
ax.text(0.02, 0.97, "Spearman 相关 %+.3f\n95%% 区间 %+.2f ~ %+.2f（按药重抽样）" % (rho, lo, hi), transform=ax.transAxes,
        va="top", ha="left", fontsize=9.5, color=INK, bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GRID))
heading(ax, "靶点多的细胞，并不是药反应特别的细胞",
        "T 细胞和 NK 细胞（4 种）× 120 种药 = 480 个组合；每个点是一种药在一种细胞里")
fig.savefig(os.path.join(FIG, "q4_fig1_expression_vs_specificity.png"), bbox_inches="tight"); plt.close(fig)
print("fig1 rho %.3f CI %.3f %.3f" % (rho, lo, hi))

# ---------------- 图 2：三组药对的相似度 ----------------
Pp = pd.read_csv(os.path.join(D, "6.2_作用方式与跨细胞响应模式", "out", "pairs_all.csv"))
order = [("same_moa", "作用方式相同", 2), ("shared_target", "只共享一个靶点", 1), ("unrelated", "无关", 0)]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
rng = np.random.default_rng(1); labels = []
for g, lab, yv in order:
    v = Pp.loc[Pp.group == g, "cos"].to_numpy(float); yy = yv + rng.uniform(-0.17, 0.17, len(v))
    if g == "unrelated":
        ax.scatter(v, yy, s=5, color=GRAY, alpha=0.13, linewidth=0)
    elif g == "shared_target":
        ax.scatter(v, yy, s=24, color=GRAY, alpha=0.85, edgecolor="white", linewidth=0.6)
    else:
        ax.scatter(v, yy, s=34, color=BLUE, alpha=0.9, edgecolor="white", linewidth=0.6, zorder=3)
    m = v.mean()
    ax.plot([m, m], [yv - 0.3, yv + 0.3], color=INK, linewidth=2, solid_capstyle="round", zorder=4)
    ax.text(m, yv + 0.34, "平均 %.2f" % m, ha="center", va="bottom", fontsize=9, color=INK)
    labels.append("%s\n（%d 对）" % (lab, len(v)))
ax.axvline(0, color=AXIS, linewidth=0.8, zorder=0)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels(labels); ax.set_ylim(-0.6, 2.8)
ax.set_xlabel("两种药在各细胞之间反应差异的相似度（余弦，1 表示完全相同）")
style(ax, "x")
heading(ax, "作用方式相同的药，细胞之间的反应差异更像",
        "只共享一个靶点基因的药，和无关的药差不多；“相同”比“只共享”高，p = 0.002（置换检验）")
fig.savefig(os.path.join(FIG, "q4_fig2_mechanism_similarity.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- 图 3：AXL 那一对在 78 对中的位置 ----------------
C = pd.read_csv(os.path.join(D, "6.2_作用方式与跨细胞响应模式", "out", "anchor_specific_cos.csv")); C = C[C.analysis == "median"]
rows = [("Myeloid cells", "髓系\n（AXL 只在这里表达）", 1), ("B cells", "B 细胞\n（对照）", 0)]
fig, ax = plt.subplots(figsize=(6.6, 3.4))
rng = np.random.default_rng(2)
for cell, lab, yv in rows:
    S = C[C.cell == cell]; v = S.cos.to_numpy(float)
    axl = (((S.drug_a == "Foretinib") & (S.drug_b == "R428")) | ((S.drug_a == "R428") & (S.drug_b == "Foretinib"))).to_numpy()
    yy = yv + rng.uniform(-0.14, 0.14, len(v))
    ax.scatter(v[~axl], yy[~axl], s=26, color=GRAY, alpha=0.85, edgecolor="white", linewidth=0.6)
    va = v[axl][0]
    ax.scatter([va], [yv], s=64, color=BLUE, edgecolor="white", linewidth=1.4, zorder=4)
    q90 = np.quantile(v, 0.9)
    ax.plot([q90, q90], [yv - 0.26, yv + 0.26], color=INK2, linewidth=1.2, zorder=3)
    ax.text(q90, yv - 0.3, "前 10% 分界", ha="center", va="top", fontsize=8.5, color=INK2)
    rank = 1 + int((v > va).sum())
    ax.annotate("两种 AXL 抑制剂：第 %d 名 / %d" % (rank, len(v)), xy=(va, yv), xytext=(va, yv + 0.34),
                ha="center", va="bottom", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.axvline(0, color=AXIS, linewidth=0.8, zorder=0)
ax.set_yticks([1, 0]); ax.set_yticklabels([r[1] for r in rows]); ax.set_ylim(-0.6, 1.75)
ax.set_xlabel("两种药“这种细胞特有的反应”的相似度（余弦）")
style(ax, "x")
heading(ax, "两种 AXL 抑制剂在髓系里的特殊反应并不相像",
        "13 种锚点药两两组成 78 对；蓝点是 Foretinib 和 R428 这一对，灰点是其余各对")
fig.savefig(os.path.join(FIG, "q4_fig3_axl_myeloid.png"), bbox_inches="tight"); plt.close(fig)
print("done")
