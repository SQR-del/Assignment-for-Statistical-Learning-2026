"""19_嵌入网络融合: ported from the teammate branch (its methods/13_final_blend) through code/emb_adapter.py."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main
from emb_adapter import harness_predict

predict = harness_predict('blend_b')


if __name__ == '__main__':
    main(predict, __file__)
