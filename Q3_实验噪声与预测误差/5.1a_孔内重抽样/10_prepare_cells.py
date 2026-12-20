"""10_prepare_cells.py  阶段 0 第 1 步：每种细胞类型的单细胞级计数矩阵（供细胞级重抽样用）。
步骤与 Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/00_prepare_official.py 完全相同（读 adata_train.parquet，删去 adata_excluded_ids.csv 中的条目），
只是不按孔求和，而是逐个细胞保存。基因顺序 = cache_official/genes.txt，样本编号 = cache_official/<细胞类型>_samples.csv 的行号。
输出（Q3_实验噪声与预测误差/cache_cells/）：每种细胞类型
  <tag>_p.i64   每个细胞的起点（长度 细胞数+1；即"基因 x 细胞"矩阵的 CSC 列指针）
  <tag>_i.i32   基因下标（0 起）
  <tag>_x.i32   计数
  <tag>_cells.csv  obs_id, sample_idx（0 起，对应 <tag>_samples.csv 的行）
检查：每个样本的细胞计数之和必须与 cache_official/<tag>.i32 逐元素相等。
"""
import os, time, zipfile
import numpy as np, pandas as pd, pyarrow.parquet as pq

t0 = time.time()
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); D = P + "/data"; Q2 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现"
OUT = P + "/Q3_实验噪声与预测误差/cache_cells"; os.makedirs(OUT, exist_ok=True)
tag = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s)

meta = pd.read_csv(D + "/adata_obs_meta.csv")
tab = pq.read_table(D + "/adata_train.parquet", columns=["obs_id", "gene", "count"], read_dictionary=["obs_id", "gene"]).unify_dictionaries().combine_chunks()
oc, gc = tab.column("obs_id").chunk(0), tab.column("gene").chunk(0)
obs_dict = oc.dictionary.to_numpy(zero_copy_only=False); gene_dict = gc.dictionary.to_numpy(zero_copy_only=False)
o = oc.indices.to_numpy().astype(np.int64); g = gc.indices.to_numpy().astype(np.int64); cnt = tab.column("count").chunk(0).to_numpy().astype(np.int64)
del tab
print("entries", len(o), "[%.0fs]" % (time.time() - t0), flush=True)
zp = Q2 + "/adata_excluded_ids.csv.zip"
ex = pd.read_csv(zipfile.ZipFile(zp).open("adata_excluded_ids.csv")) if os.path.isfile(zp) else pd.read_csv(D + "/adata_excluded_ids.csv")
om = {x: i for i, x in enumerate(obs_dict)}; gm = {x: i for i, x in enumerate(gene_dict)}
NGD = len(gene_dict)
keep = ~np.isin(o * NGD + g, ex.obs_id.map(om).to_numpy().astype(np.int64) * NGD + ex.gene.map(gm).to_numpy().astype(np.int64))
o, g, cnt = o[keep], g[keep], cnt[keep]
print("after exclusion", len(o), "[%.0fs]" % (time.time() - t0), flush=True)

genes = open(Q2 + "/cache_official/genes.txt").read().split("\n")[:-1]
gpos = np.full(NGD, -1); gpos[pd.Index(gene_dict).get_indexer(genes)] = np.arange(len(genes))
assert (gpos[np.unique(g)] >= 0).all(), "a remaining gene is missing from genes.txt"
meta = meta.set_index("obs_id").loc[obs_dict].reset_index()
meta["sample"] = meta.plate_name.astype(str) + "_" + meta.well.astype(str) + "_" + meta.cell_type.astype(str)

# 按细胞排序全部条目，一次切分
order = np.argsort(o, kind="stable"); o, g, cnt = o[order], gpos[g[order]], cnt[order]
starts = np.searchsorted(o, np.arange(len(obs_dict) + 1))
for ct in sorted(meta.cell_type.unique()):
    S = pd.read_csv(Q2 + "/cache_official/" + tag(ct) + "_samples.csv")
    sidx = {s: i for i, s in enumerate(S["sample"])}
    cells = np.flatnonzero((meta.cell_type == ct).to_numpy() & (starts[1:] > starts[:-1]))
    smp = meta["sample"].to_numpy()[cells]; si = np.array([sidx[s] for s in smp])
    srt = np.lexsort((cells, si)); cells, si = cells[srt], si[srt]
    lens = starts[cells + 1] - starts[cells]
    p = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.concatenate([np.arange(starts[c], starts[c + 1]) for c in cells])
    gi = g[idx].astype(np.int32); x = cnt[idx].astype(np.int32)
    # 每个细胞内按基因排序（dgCMatrix 要求）
    for k in range(len(cells)):
        a, b = p[k], p[k + 1]; s = np.argsort(gi[a:b], kind="stable"); gi[a:b] = gi[a:b][s]; x[a:b] = x[a:b][s]
    # 检查：按样本求和 == 官方伪 bulk
    M = np.fromfile(Q2 + "/cache_official/" + tag(ct) + ".i32", "<i4").reshape(len(S), len(genes))
    rec = np.zeros_like(M, dtype=np.int64)
    np.add.at(rec, (np.repeat(si, lens), gi), x)
    ok = np.array_equal(rec, M)
    p.tofile(OUT + "/" + tag(ct) + "_p.i64"); gi.tofile(OUT + "/" + tag(ct) + "_i.i32"); x.tofile(OUT + "/" + tag(ct) + "_x.i32")
    pd.DataFrame(dict(obs_id=obs_dict[cells], sample_idx=si)).to_csv(OUT + "/" + tag(ct) + "_cells.csv", index=False)
    print("%-20s cells %6d  nnz %10d  samples %d  sum-check %s  [%.0fs]" % (ct, len(cells), p[-1], len(S), "OK" if ok else "FAILED", time.time() - t0), flush=True)
    assert ok
print("DONE [%.0fs]" % (time.time() - t0))
