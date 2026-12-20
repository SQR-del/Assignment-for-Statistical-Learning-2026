"""Baseline: predict 0 for every gene (no differential expression)."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
import numpy as np
from harness import main


def predict(tab, hidden, qry, seeds):
    return np.zeros((len(qry), tab.G))


if __name__ == '__main__':
    main(predict, __file__)
