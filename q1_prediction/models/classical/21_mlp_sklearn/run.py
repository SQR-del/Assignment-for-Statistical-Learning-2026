"""21_mlp_sklearn: ported from the teammate branch (its REPORT.md section 12) through code/classic_adapter.py."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../common/validation")]
from harness import main
from classic_adapter import harness_predict

predict = harness_predict('mlp_sklearn')


if __name__ == '__main__':
    main(predict, __file__)
