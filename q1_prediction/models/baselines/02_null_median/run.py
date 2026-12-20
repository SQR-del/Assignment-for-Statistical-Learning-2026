"""Baseline (null reference): per-gene median of the target cell type's visible non-control rows."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../common/validation")]
import numpy as np
from harness import main, by_target, visible_rows


def predict(tab, hidden, qry, seeds):
    out = np.zeros((len(qry), tab.G))
    for t, pos in by_target(tab, qry):
        out[pos] = np.median(tab.Y[visible_rows(tab, t, hidden, controls=False)], 0)
    return out


if __name__ == '__main__':
    main(predict, __file__)
