"""Baseline: mean response of the same compound in the other T/NK cell types (where observed and visible)."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
import numpy as np
from harness import main


def predict(tab, hidden, qry, seeds):
    hs = set(np.asarray(hidden).tolist()); out = np.zeros((len(qry), tab.G))
    for k, i in enumerate(qry):
        t, d = tab.c_row[i], tab.d_row[i]
        rows = [tab.row_of[(s, d)] for s in tab.TNK if s != t and (s, d) in tab.row_of and tab.row_of[(s, d)] not in hs]
        out[k] = tab.Y[rows].mean(0)
    return out


if __name__ == '__main__':
    main(predict, __file__)
