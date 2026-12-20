"""03_library.py  问题三第四步：同一行药物的标签相关，是技术因素（library）还是药物本身的相似？
关键：每个 library = 一块板的一行（12 个孔），其中恰好有 1 个 DMSO 孔（第 3 列）。DMSO 孔里没有药。
做法（每个细胞类型分别做）：
  1. 由原始计数算 DMSO 孔的 log2 CPM（只用表达足够的基因），在 6 块板 x 8 行的网格上去掉板和行的加性效应，
     剩下的 e[板, 行] = 该 library 特有的部分 + 该孔自身的噪声（主办方的设计同样只有板和行的加性项）。
  2. "DMSO 伪药" c[组, 行] = 同一组板（3 块板，各属一个供体）同一行 3 个 DMSO 孔的 e 的平均。
     它的结构和真实药完全一样：一个供体一个孔，同一行，同一组板。
  3. 弱药的官方标签与 c 的相关：同一 (组, 行) 对比 其他 (组, 行)。若同一位置的明显更高，说明同一行的共享成分是技术性的。
  4. 补充：02 中"同组不同行"再拆成同一列 / 不同列，检查列位置（设计中没有列项）是否带来共享成分。
输出: Q3_实验噪声与预测误差/00_实验设计/results/library_summary.txt, Q3_实验噪声与预测误差/00_实验设计/results/library_drug_vs_dmso.csv
"""
import os, itertools
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q2, Q3 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", P + "/Q3_实验噪声与预测误差"; OUT = Q3 + "/00_实验设计/results"
DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]
SETS = {"plate_0": "A", "plate_4": "A", "plate_5": "A", "plate_1": "B", "plate_2": "B", "plate_3": "B"}
log = open(OUT + "/library_summary.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


tag = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s)
de = pd.read_parquet(P + "/data/de_train.parquet")
genes = [c for c in de.columns if c not in ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
de = de[~de.sm_name.isin(PC)].reset_index(drop=True)
Y = de[genes].to_numpy(np.float64)
gen_off = open(Q2 + "/cache_official/genes.txt").read().split("\n")[:-1]
gpos = pd.Index(gen_off).get_indexer(genes)
wells = pd.read_csv(OUT + "/design_drug_wells.csv").set_index("sm_name")
wells["set"] = wells.plates.str.split(",").str[0].map(SETS)
NR = pd.read_csv(OUT + "/null_rows.csv")
rows8 = list("ABCDEFGH")

out = []
for ct in ["NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells", "B cells", "Myeloid cells"]:
    S = pd.read_csv(Q2 + "/cache_official/" + tag(ct) + "_samples.csv")
    M = np.fromfile(Q2 + "/cache_official/" + tag(ct) + ".i32", "<i4").reshape(len(S), len(gen_off))[:, gpos].astype(np.float64)
    dm = (S.sm_name == DMSO).to_numpy(); Sd = S[dm].reset_index(drop=True); Md = M[dm]
    expr = (Md / Md.sum(1, keepdims=True) * 1e6).mean(0) > 10            # DMSO 平均 CPM > 10 的基因
    L = np.log2(Md[:, expr] / Md.sum(1, keepdims=True) * 1e6 + 0.5)
    # 6 x 8 网格；去掉板和行的加性效应（每格恰好 1 个孔）
    grid = np.full((6, 8, expr.sum()), np.nan); plates = sorted(SETS)
    for i, r in Sd.iterrows(): grid[plates.index(r.plate_name), rows8.index(r.row)] = L[i]
    e = grid - np.nanmean(grid, 1, keepdims=True) - np.nanmean(grid, 0, keepdims=True) + np.nanmean(grid, (0, 1), keepdims=True)
    c = {(s, r): e[[plates.index(p) for p in plates if SETS[p] == s], rows8.index(r)].mean(0) for s in "AB" for r in rows8}
    # 弱药（02 中 RMS 最低的一半）；B / 髓系只有 15 种药，全部用
    g = NR[NR.cell_type == ct]
    sel = g if len(g) < 50 else g[g["rank"] <= .5]
    yi = de.index[(de.cell_type == ct) & de.sm_name.isin(sel.sm_name)]
    for i in yi:
        d = de.sm_name[i]; s0, r0 = wells.loc[d, "set"], wells.loc[d, "rows"]
        y = Y[i][expr]
        for (s, r), v in c.items():
            rel = "same_pos" if (s, r) == (s0, r0) else "same_row_other_set" if r == r0 else "same_set_other_row" if s == s0 else "other"
            out.append(dict(cell_type=ct, sm_name=d, set=s, row=r, rel=rel, r=np.corrcoef(y, v)[0, 1]))
    # DMSO 伪药之间：同一行、不同组板（共用行效应以外的东西为 0，应接近 0）
    cc = [np.corrcoef(c[("A", r)], c[("B", r)])[0, 1] for r in rows8]
    say("%-20s 表达基因 %d | 两组板同一行的 DMSO 伪药相关 中位数 %+.3f" % (ct, expr.sum(), np.median(cc)))

O = pd.DataFrame(out); O.to_csv(OUT + "/library_drug_vs_dmso.csv", index=False)
say("\n== 弱药官方标签 与 DMSO 伪药 的相关，按位置关系 ==")
say("same_pos = 药和这 3 个 DMSO 孔在同样的 3 个 library 中；same_row_other_set = 同一行但另一组板；same_set_other_row = 同一组板另一行。")
say(O.groupby(["cell_type", "rel"]).r.agg(["size", "mean", "median"]).round(3).to_string())
say("\n同一位置的药数（细胞类型: 平均相关 > 0 的比例）:")
for ct, g in O[O.rel == "same_pos"].groupby("cell_type"):
    say("  %-20s %d 种药, 相关 > 0 的比例 %.2f, 相关 > 0.1 的比例 %.2f" % (ct, len(g), (g.r > 0).mean(), (g.r > .1).mean()))

say("\n== 补充：弱药两两相关，同组不同行再拆成同列 / 不同列 ==")
PR = pd.read_csv(OUT + "/null_pairs.csv")
ss = PR[PR.rel == "same_set"].copy()
ss["same_col"] = [wells.loc[a, "cols"] == wells.loc[b, "cols"] for a, b in zip(ss.a, ss.b)]
say(ss.groupby(["cell_type", "same_col"]).r.agg(["size", "mean", "median"]).round(3).to_string())
log.close()
