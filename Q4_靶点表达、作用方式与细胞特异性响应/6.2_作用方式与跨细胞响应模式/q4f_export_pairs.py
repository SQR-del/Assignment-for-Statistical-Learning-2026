"""q4f_export_pairs.py  为画图导出检查 1 的全部药对及分组（计算与 q4f_checks.py 检查 1 相同，不改变结论）。输出 out/pairs_all.csv"""
import os
import numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
O4 = os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs")
Z = np.load(os.path.join(O4, "interaction_resid.npz")); drugs = [str(x) for x in Z["drugs"]]
X = np.transpose(Z["R"], (1, 0, 2)).reshape(len(drugs), -1).astype(np.float64)
X /= np.linalg.norm(X, axis=1, keepdims=True)
ann = pd.read_csv(os.path.join(O4, "target_annotation.csv")).set_index("sm_name")
keep, moa, targ = [], [], []
for i, d in enumerate(drugs):
    if d not in ann.index:
        continue
    m, t = ann.loc[d, "moa"], ann.loc[d, "matched_symbols"]
    if not isinstance(m, str) or m == "unannotated" or not isinstance(t, str):
        continue
    keep.append(i); moa.append(m); targ.append({x for x in t.split(";") if x})
C = X[keep] @ X[keep].T; n = len(keep)
rows = []
for a in range(n):
    for b in range(a + 1, n):
        same = moa[a] == moa[b]; shared = bool(targ[a] & targ[b])
        rows.append(dict(drug_a=drugs[keep[a]], drug_b=drugs[keep[b]], moa_a=moa[a], moa_b=moa[b],
                         group="same_moa" if same else ("shared_target" if shared else "unrelated"), cos=float(C[a, b])))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "pairs_all.csv"), index=False)
print(D.groupby("group").cos.agg(["count", "mean"]).round(3).to_string())
