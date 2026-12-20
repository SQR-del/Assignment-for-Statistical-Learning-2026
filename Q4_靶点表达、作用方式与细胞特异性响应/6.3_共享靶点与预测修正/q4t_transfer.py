"""q4t_transfer.py  问题四第 2 步：靶点相同的药，能不能帮助预测。原登记见 registered/PLAN.md。当前版在每折计算两项强度时都排除留出组。

用法（服务器，使用当前目录结构，登记原版见 registered/）：
    python3 q4t_transfer.py
顺序：E2（T/NK，局部 KRR，选 w）→ E1（B/髓系同靶点锚点对，局部 KRR 与最终模型）→ E3（官方测试药，只描述）→ 汇总。
每一折的预测缓存在 out/cache/，中断后重跑会跳过已完成的折。
输出：out/e2_rows.csv、out/e1_rows.csv、out/e3_rows.csv、out/summary.txt
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
sys.path.insert(0, os.path.join(P, "00_数据探索与内部验证/2_如何在训练数据中检验泛化")); sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src"))
os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
from common import Table, rms   # noqa: E402
from harness import masked, krr  # noqa: E402

WGRID = [round(0.1 * i, 1) for i in range(11)]
W_SENS = 0.5
SEEDS = 3
LOG = []


def say(s=""):
    print(s, flush=True); LOG.append(str(s))


tab = Table(); Y = tab.Y; NAME = tab.comps
ann = pd.read_csv(os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应/6.1_靶点相对表达与响应特异性", "outputs", "target_annotation.csv"))
TARG = {}
for r in ann.itertuples():
    g = [] if pd.isna(r.matched_symbols) else [x for x in str(r.matched_symbols).split(";") if x]
    if g and r.sm_name in tab.DI:
        TARG[tab.DI[r.sm_name]] = set(g)
ANC = list(tab.ANC)


def partners(d, pool):
    return [p for p in pool if p != d and d in TARG and p in TARG and TARG[d] & TARG[p]]


def source_strengths(table, held_out):
    """Use the same visible sources for the query and its partner in this fold."""
    sources = [c for c in table.SRC if c != held_out]
    return {
        d: float(rms(table.Y[[table.row_of[c, d] for c in sources]].mean(axis=0)))
        for d in range(len(table.comps))
        if all((c, d) in table.row_of for c in sources)
    }


def kfac(d, p, strength):
    return min(1.0, strength[d] / strength[p])


BLEND = None


def load_blend():
    global BLEND
    spec = importlib.util.spec_from_file_location("blend_v2_run", os.path.join(P, "Q1_跨细胞预测模型/模型/3.4_模型融合与评测结果/15_融合模型", "run.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); BLEND = m.predict


def run(model, hidden, qry, key):
    """Predictions for the rows `qry` with the rows `hidden` masked (cached on disk under `key`)."""
    f = os.path.join(CACHE, "%s__%s.npy" % (model, key))
    if os.path.exists(f):
        return np.load(f)
    hidden = np.array(sorted({int(i) for i in hidden})); qry = np.array([int(i) for i in qry])
    t0 = time.time()
    pred = krr(masked(tab, hidden), hidden, qry, 2) if model == "krr" else BLEND(masked(tab, hidden), hidden, qry, SEEDS)
    assert pred.shape == (len(qry), tab.G) and np.isfinite(pred).all()
    np.save(f, pred)
    say("  [%s] %s  %.0fs" % (model, key, time.time() - t0))
    return pred


def e2():
    say("== E2  T/NK（协议 A 的结构），基础模型：局部 KRR ==")
    rows = []
    for o in tab.TNK:
        strength = source_strengths(tab, o)
        hid = np.flatnonzero((tab.c_row == o) & ~tab.ctrl & ~np.isin(tab.d_row, ANC))
        qry = [int(i) for i in hid if tab.d_row[i] in tab.QOFF]
        vis = [a for a in ANC if (o, a) in tab.row_of]
        qs = [i for i in qry if partners(tab.d_row[i], vis)]
        if not qs:
            continue
        base = run("krr", hid, qs, "A_o%d_q%d" % (o, len(qs)))
        res = {}
        for p in sorted({p for i in qs for p in partners(tab.d_row[i], vis)}):
            ip = tab.row_of[(o, p)]
            res[p] = Y[ip] - run("krr", np.append(hid, ip), [ip], "A_o%d_p%d" % (o, p))[0]
        for j, i in enumerate(qs):
            d = tab.d_row[i]; ps = partners(d, vis)
            x = np.mean([kfac(d, p, strength) * res[p] for p in ps], 0)
            row = dict(cell=tab.cells[o], drug=NAME[d], partners=";".join(NAME[p] for p in ps),
                       k=";".join("%.2f" % kfac(d, p, strength) for p in ps), strength=strength[d], zero=float(rms(Y[i])))
            row.update({"w%.1f" % w: float(rms(Y[i] - (base[j] + w * x))) for w in WGRID})
            rows.append(row)
    E = pd.DataFrame(rows); E.to_csv(os.path.join(OUT, "e2_rows.csv"), index=False)
    cols = ["w%.1f" % w for w in WGRID]; m = E[cols].mean()
    wstar = WGRID[int(np.argmin(m.values))]
    say("行数 %d（%d 种药，4 种 T/NK 细胞）" % (len(E), E.drug.nunique()))
    say("各 w 的平均行误差：" + "  ".join("%.1f:%.7f" % (w, v) for w, v in zip(WGRID, m.values)))
    say("折内重算强度后选定 w* = %.1f（按未舍入的平均行误差最小化）" % wstar)
    loco = []
    for c in sorted(E.cell.unique()):
        tr, te = E[E.cell != c], E[E.cell == c]
        wc = WGRID[int(np.argmin(tr[cols].mean().values))]
        loco.append(dict(cell=c, rows=len(te), w=wc, base=te["w0.0"].mean(), corrected=te["w%.1f" % wc].mean(),
                         improved=int((te["w%.1f" % wc] < te["w0.0"]).sum())))
    L = pd.DataFrame(loco)
    say("留一种细胞选 w（在其余三种细胞上选，在这种细胞上评估）：")
    say(L.round(4).to_string(index=False))
    say("  合计（按行加权）：基础 %.4f → 修正 %.4f；变好的行 %d / %d" % (
        (L.base * L.rows).sum() / L.rows.sum(), (L.corrected * L.rows).sum() / L.rows.sum(), L.improved.sum(), L.rows.sum()))
    say()
    return wstar


def e1(model, wstar):
    say("== E1  B/髓系锚点里的同靶点药对，基础模型：%s ==" % ("最终模型 15_融合模型" if model == "blend" else "局部 KRR"))
    rows = []
    for t in tab.SPARSE:
        strength = source_strengths(tab, t)
        for d in ANC:
            ps = partners(d, ANC)
            if not ps:
                continue
            i = tab.row_of[(t, d)]
            base = run(model, [i], [i], "V1_t%d_d%d" % (t, d))[0]
            xs = []
            for p in ps:
                a, b = sorted((d, p)); ia, ib = tab.row_of[(t, a)], tab.row_of[(t, b)]
                pp = run(model, [ia, ib], [ia, ib], "V1pair_t%d_d%d_d%d" % (t, a, b))
                xs.append(kfac(d, p, strength) * (Y[tab.row_of[(t, p)]] - pp[0 if p == a else 1]))
            x = np.mean(xs, 0)
            rows.append(dict(model=model, cell=tab.cells[t], drug=NAME[d], partners=";".join(NAME[p] for p in ps),
                             k=";".join("%.2f" % kfac(d, p, strength) for p in ps), zero=float(rms(Y[i])),
                             selected_w=wstar, corrected_w03=float(rms(Y[i] - (base + 0.3 * x))),
                             base=float(rms(Y[i] - base)), corrected=float(rms(Y[i] - (base + wstar * x))),
                             corrected_w05=float(rms(Y[i] - (base + W_SENS * x))), row=int(i)))
    E = pd.DataFrame(rows)
    folder = {"krr": "3.1_局部核岭回归/05a_局部核岭回归", "blend": "3.4_模型融合与评测结果/15_融合模型"}[model]
    R = pd.read_csv(os.path.join(P, "Q1_跨细胞预测模型/模型", folder, "rows.csv")); R = R[R.proto == "V1"]
    ref = dict(zip(R.row, R.err)); diff = max(abs(r.base - ref[r.row]) for r in E.itertuples())
    tol = 1e-6 if model == "krr" else 5e-3
    say("核对：单行折的误差 vs Q1_跨细胞预测模型/模型/%s/rows.csv，最大差 %.2e（容许 %.0e）" % (folder, diff, tol))
    assert diff < tol, "重算的折与验证框架不一致，按事先约定停止"
    show = E.drop(columns=["model", "row"]).copy()
    show["change"] = show.corrected - show.base
    say(show.round(3).to_string(index=False))
    n_imp = int((E.corrected < E.base).sum()); n_imp05 = int((E.corrected_w05 < E.base).sum())
    say("平均行误差：基础 %.4f → 修正（w*=%.1f）%.4f，变好 %d / %d 行；w=0.5：%.4f，变好 %d / %d 行" % (
        E.base.mean(), wstar, E.corrected.mean(), n_imp, len(E), E.corrected_w05.mean(), n_imp05, len(E)))
    say()
    return E


def e3(wstar):
    say("== E3  官方测试药中有锚点同伴的（只描述：修正量多大；不评估、不提交）==")
    path = os.path.join(P, "results", "methods", "15_融合模型", "15_融合模型_kaggle_ids.csv")
    if not os.path.exists(path):
        say("找不到 %s，跳过 E3" % path); return None
    sub = pd.read_csv(path).set_index("id")
    rows = []
    strengths = {t: source_strengths(tab, t) for t in tab.SPARSE}
    for idx, r in tab.kaggle.iterrows():
        t = tab.CI[r.cell_type]; d = tab.DI[r.sm_name]; ps = partners(d, ANC)
        if not ps:
            continue
        strength = strengths[t]
        pred = sub.loc[idx, tab.genes].to_numpy(float)
        x = np.mean([kfac(d, p, strength) * (Y[tab.row_of[(t, p)]] - run("blend", [tab.row_of[(t, p)]], [tab.row_of[(t, p)]],
                                                                "V1_t%d_d%d" % (t, p))[0]) for p in ps], 0)
        rows.append(dict(cell=r.cell_type, drug=r.sm_name, partners=";".join(NAME[p] for p in ps),
                         k=";".join("%.2f" % kfac(d, p, strength) for p in ps), pred_rms=float(rms(pred)),
                         selected_w=wstar, change_rms_wstar=float(rms(wstar * x)), change_rms_w05=float(rms(W_SENS * x)),
                         cos_change_pred=float(np.dot(pred, x) / (np.linalg.norm(pred) * np.linalg.norm(x) + 1e-12))))
    E = pd.DataFrame(rows).sort_values("change_rms_w05", ascending=False)
    E.to_csv(os.path.join(OUT, "e3_rows.csv"), index=False)
    say("测试行 %d（%d 种药）" % (len(E), E.drug.nunique()))
    say(E.round(3).to_string(index=False))
    say()
    return E


if __name__ == "__main__":
    say("q4t_transfer.py  开始于 %s" % time.strftime("%Y-%m-%d %H:%M"))
    pairs = sorted({tuple(sorted((a, p))) for a in ANC for p in partners(a, ANC)})
    say("锚点里的同靶点药对：" + "；".join("%s–%s（%s）" % (NAME[a], NAME[b], ",".join(sorted(TARG[a] & TARG[b])))
                                   for a, b in pairs))
    say()
    say("选权强度只使用当折可见来源，0.3 仅作旧版对照。")
    wstar = e2()
    Ek = e1("krr", wstar)
    load_blend()
    Eb = e1("blend", wstar)
    pd.concat([Ek, Eb]).to_csv(os.path.join(OUT, "e1_rows.csv"), index=False)
    ok = Eb.corrected.mean() < Eb.base.mean() and (Eb.corrected < Eb.base).sum() > len(Eb) / 2
    say("== 修正后按原判据复核（最终模型、w*）：%s ==" % ("有效" if ok else "无效（阴性结果）"))
    say()
    e3(wstar)
    say("结束于 %s" % time.strftime("%Y-%m-%d %H:%M"))
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
