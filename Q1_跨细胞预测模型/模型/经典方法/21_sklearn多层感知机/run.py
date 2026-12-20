"""21_sklearn多层感知机: ported from the teammate branch (its REPORT.md section 12) through code/classic_adapter.py."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main
from classic_adapter import harness_predict

predict = harness_predict('mlp_sklearn')


if __name__ == '__main__':
    main(predict, __file__)
