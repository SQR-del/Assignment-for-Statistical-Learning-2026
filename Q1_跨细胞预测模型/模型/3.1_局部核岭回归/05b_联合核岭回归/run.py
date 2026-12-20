"""Joint KRR (联合 KRR): kernel ridge on exactly the base network's inputs, rows and output space (code/krr_joint.py).
RBF kernel (gamma0 = 0.25), the network's row-RMSE loss (iteratively re-weighted), lam = 0.003: the best base-input
configuration of the grid in results/krr_joint_study (selected on these same folds, so its score is optimistic)."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main
from nn import Config, prepare
from krr_joint import KRRJoint


def predict(tab, hidden, qry, seeds):
    S = prepare(tab, hidden, Config())
    return KRRJoint(S, tab.G, kind='rbf', gamma0=0.25, use_ate=False).predict(qry, lam=0.003, loss='mrrmse')


if __name__ == '__main__':
    main(predict, __file__)
