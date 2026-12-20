"""nn_v2 variant 'base_I1_I2' with the tuned settings K=32, epochs=800, dropout=0.2 (everything else as 09_第一版幅度网络加类比编码)."""
import os, sys
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
from harness import main, SEED

TUNED = dict(K=32, epochs=800, dropout=0.2)


def predict(tab, hidden, qry, seeds):
    from nn_v2 import Config, prepare, ensemble_predict
    cfg = Config(**TUNED); S = prepare(tab, hidden, cfg)
    return ensemble_predict(S, tab, qry, 'base_I1_I2', seeds, SEED, cfg)[0]


if __name__ == '__main__':
    main(predict, __file__)
