"""Base network (4th-place style, code/nn.py variant 'base'): leave-one-out target encodings on TSVD components -> MLP ensemble."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main, nn


def predict(tab, hidden, qry, seeds):
    return nn(tab, hidden, qry, 'base', seeds)


if __name__ == '__main__':
    main(predict, __file__)
