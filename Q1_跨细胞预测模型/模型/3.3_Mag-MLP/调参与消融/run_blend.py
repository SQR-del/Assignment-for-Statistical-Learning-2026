"""blend（0.4 * base_I2 + 0.4 * base_I1_I2 + 0.2 * 局部 KRR），两个网络用 nn_v2 并带 Config 覆盖项。覆盖项为空时等于 methods/10_第一版融合。
用法: CUDA_VISIBLE_DEVICES=3 python run_blend.py <名称> '<Config 覆盖项 JSON>' [--seeds 3] [--base-seed N]     输出: results/调参与消融/blend_<名称>/
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path[:0] = [os.path.join(_R, "src"), os.path.join(_R, "../00_数据探索与内部验证/2_如何在训练数据中检验泛化")]
import harness
from harness import PROJ, krr


def main():
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("overrides"); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--base-seed", type=int, default=harness.SEED); a = p.parse_args(); ov = json.loads(a.overrides)
    from nn_v2 import Config, prepare, ensemble_predict

    def predict(tab, hidden, qry, seeds):
        cfg = Config(**ov); S = prepare(tab, hidden, cfg)
        f = lambda v: ensemble_predict(S, tab, qry, v, seeds, a.base_seed, cfg)[0]
        return 0.4 * f("base_I2") + 0.4 * f("base_I1_I2") + 0.2 * krr(tab, hidden, qry, 2)

    out = os.path.join(HERE, "runs", "blend_" + a.name); os.makedirs(out, exist_ok=True)
    json.dump(dict(overrides=ov, seeds=a.seeds, base_seed=a.base_seed), open(os.path.join(out, "config.json"), "w"))
    harness.evaluate(predict, a.seeds, out)


if __name__ == "__main__":
    main()
