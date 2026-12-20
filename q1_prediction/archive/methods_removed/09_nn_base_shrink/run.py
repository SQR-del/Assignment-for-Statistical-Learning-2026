"""4th-place post-processing (shrink part, M = 1) applied to the base network: p * min(mean|p|^0.6, 1) per row."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../common/validation")]
import numpy as np
from harness import main, nn


def predict(tab, hidden, qry, seeds):
    p = nn(tab, hidden, qry, 'base', seeds)
    return p * np.minimum(np.abs(p).mean(1, keepdims=True) ** 0.6, 1.0)


if __name__ == '__main__':
    main(predict, __file__)
