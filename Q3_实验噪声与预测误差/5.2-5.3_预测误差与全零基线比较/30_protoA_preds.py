"""30_protoA_preds.py  阶段 4 的输入：重跑 00_数据探索与内部验证/2_如何在训练数据中检验泛化/validate.py 的协议 A 四折（同样的种子与设置），只为保存逐行的预测范数。
validate.py 只存了逐行误差，"去收缩"情景需要 ||预测|| 与 ||真实||，所以这里重算。不改 results/ 下的任何文件。
复现检查：逐行误差与 00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/rows.csv 比较，最大差 < 1e-3（GPU 非确定性允许微小差异），否则停止。
输出: Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage4_protoA_preds.csv（每行 × 模型：ms_pred = mean(ŷ^2)，ms_y = mean(y^2)，ip = mean(ŷ·y)，err）
"""
import os, sys
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src")); os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
import numpy as np, pandas as pd
from common import Table, rms
from krr import krr_predict
from nn import Config, prepare, ensemble_predict
cfg = Config(); tab = Table(); Y = tab.Y; row_of = tab.row_of; nC = len(tab.comps); w = (0.4, 0.4, 0.2)
recs = []
for o in tab.TNK:
    hid = np.flatnonzero((tab.c_row == o) & ~tab.ctrl & ~np.isin(tab.d_row, tab.ANC))
    qry = np.array([i for i in hid if tab.d_row[i] in tab.QOFF]); S = prepare(tab, hid, cfg); truth = Y[qry]; outs = {}
    for v in ("base_I2", "base_I1_I2"): outs[v], _ = ensemble_predict(S, tab, qry, v, 3, 20260930, cfg)
    src = [s for s in tab.SRC if s != o]; qc = [tab.d_row[i] for i in qry]
    for ver in (1, 2): outs["krr_v%d" % ver] = krr_predict(Y, row_of, nC, o, src, tab.ANC, qc, ver, skip=set(tab.CTRLC))
    outs["blend"] = w[0] * outs["base_I2"] + w[1] * outs["base_I1_I2"] + w[2] * outs["krr_v2"]
    for v, pp in outs.items():
        for j, i in enumerate(qry):
            recs.append(dict(variant=v, name=tab.cells[o], row=int(i), sm_name=tab.comps[tab.d_row[i]], ms_pred=float(np.mean(pp[j] ** 2)),
                             ms_y=float(np.mean(truth[j] ** 2)), ip=float(np.mean(pp[j] * truth[j])), err=float(rms(pp[j] - truth[j]))))
    print("done", tab.cells[o], flush=True)
R = pd.DataFrame(recs)
V = pd.read_csv(os.path.join(P, "00_数据探索与内部验证/2_如何在训练数据中检验泛化", "results", "rows.csv")); V = V[V.proto == "A"]
m = R.merge(V, on=["variant", "name", "row"], suffixes=("", "_v")); d = (m.err - m.err_v).abs().max()
print("matched", len(m), "of", len(R), "max |err diff|", d); assert len(m) == len(R) and d < 1e-3
R.to_csv(os.path.join(P, "Q3_实验噪声与预测误差", "5.2-5.3_预测误差与全零基线比较/results", "stage4_protoA_preds.csv"), index=False)
