"""Final model: 0.4 * base_I2 + 0.4 * base_I1_I2 + 0.2 * KRR v2 (same as code/predict.py)."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main, krr, nn
from nn import Config, prepare


def predict(tab, hidden, qry, seeds):
    S = prepare(tab, hidden, Config())
    return (0.4 * nn(tab, hidden, qry, 'base_I2', seeds, S) + 0.4 * nn(tab, hidden, qry, 'base_I1_I2', seeds, S)
            + 0.2 * krr(tab, hidden, qry, 2))


if __name__ == '__main__':
    main(predict, __file__)
