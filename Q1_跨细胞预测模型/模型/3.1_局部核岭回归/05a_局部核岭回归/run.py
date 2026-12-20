"""Local KRR (局部 KRR, version 2 of code/krr.py): KRR v1 + projection of the source shift on 64 components + clipping; c=0.4, alpha=3."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main, krr


def predict(tab, hidden, qry, seeds):
    return krr(tab, hidden, qry, 2)


if __name__ == '__main__':
    main(predict, __file__)
