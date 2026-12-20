"""30b_protoA_preds_v2.py  与 30_protoA_preds.py 相同，但针对当前最好的模型 v2_blend（私榜 0.734）及其两个网络分量。
完全按 q1_prediction/models/anchor_transfer/15_blend_v2/run.py 的做法：nn_v2，K=32、800 轮、dropout 0.2；blend = 0.4 base_I2 + 0.4 base_I1_I2 + 0.2 KRR v2；
协议 A 的折与掩码用 common/validation/harness.py 的 folds / masked，种子 3 个（与 q1_prediction/models/anchor_transfer/1x_*/rows.csv 相同）。
复现检查：逐行误差与 q1_prediction/models/anchor_transfer/{13,14,15}_*/rows.csv 比较，最大差 < 1e-3（GPU 非确定性），否则停止。
输出: q3_noise/05_comparison/results/stage4_protoA_preds_v2.csv（列同 30 号脚本的输出）
"""
import os, sys
from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(P, "common/validation")); sys.path.insert(0, os.path.join(P, "q1_prediction/src")); os.chdir(os.path.join(P, "q1_prediction/src"))
import numpy as np, pandas as pd
from harness import folds, masked, krr, SEED
from common import Table, rms
from nn_v2 import Config, prepare, ensemble_predict
tab = Table(); Y = tab.Y; cfg = Config(K=32, epochs=800, dropout=0.2); recs = []
for proto, name, hid, qry in folds(tab):
    if proto != "A": continue
    T = masked(tab, hid); S = prepare(T, hid, cfg); outs = {}
    for v in ("base_I2", "base_I1_I2"): outs["v2_" + v] = ensemble_predict(S, T, qry, v, 3, SEED, cfg)[0]
    outs["krr_v2"] = krr(T, hid, qry, 2)
    outs["blend_v2"] = 0.4 * outs["v2_base_I2"] + 0.4 * outs["v2_base_I1_I2"] + 0.2 * outs["krr_v2"]
    truth = Y[qry]
    for v, pp in outs.items():
        for j, i in enumerate(qry):
            recs.append(dict(variant=v, name=name, row=int(i), sm_name=tab.comps[tab.d_row[i]], ms_pred=float(np.mean(pp[j] ** 2)),
                             ms_y=float(np.mean(truth[j] ** 2)), ip=float(np.mean(pp[j] * truth[j])), err=float(rms(pp[j] - truth[j]))))
    print("done", name, flush=True)
R = pd.DataFrame(recs)
for v, f in (("v2_base_I2", "13_nn_v2_base_I2"), ("v2_base_I1_I2", "14_nn_v2_base_I1_I2"), ("blend_v2", "15_blend_v2")):
    H = pd.read_csv(os.path.join(P, "q1_prediction/models", "anchor_transfer", f, "rows.csv")); H = H[H.proto == "A"]
    m = R[R.variant == v].merge(H, on=["name", "row"], suffixes=("", "_h")); d = (m.err - m.err_h).abs().max()
    print(v, "matched", len(m), "max |err diff|", d); assert len(m) == 514 and d < 1e-3
R.to_csv(os.path.join(P, "q3_noise", "05_comparison/results", "stage4_protoA_preds_v2.csv"), index=False)
