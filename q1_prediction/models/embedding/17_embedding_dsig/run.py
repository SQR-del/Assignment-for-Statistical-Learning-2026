"""17_embedding_dsig: ported from the teammate branch (its methods/08_hybrid) through code/emb_adapter.py."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../common/validation")]
from harness import main
from emb_adapter import harness_predict

predict = harness_predict('hybrid')


if __name__ == '__main__':
    main(predict, __file__)
