# 本地小测试：零信号模拟，c ~ N(0, 1-k^2)，检查 naive 偏高、npmle/scale 接近 oracle
import importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("m", "02_resampling/16_debias.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(1); n = 3000; df = 420.
k = np.sqrt(rng.uniform(0.4, 1.0, n)); c = rng.normal(0, np.sqrt(1 - k**2 + 1e-9))
t = c + k * rng.normal(size=n)
Tb = t[None, :] + k[None, :] * rng.normal(size=(100, n))
naive = m.f(Tb, df).var(0, ddof=1).mean()
R = np.abs(t).max() + 6 * k.max() + 1; cg = m.H * np.arange(-int(np.ceil(R / m.H)), int(np.ceil(R / m.H)) + 1)
kg = np.exp(np.linspace(np.log(k.min()*.999), np.log(k.max()*1.001), m.NK_GRID)); Hk = m.interp_k(m.var_table(cg, kg, df), kg, k)
true = np.mean([np.var(m.f(ci + ki * rng.normal(size=4000), df)) for ci, ki in zip(c[:300], k[:300])])
true_all = (Hk[np.arange(n), np.clip(np.round((c - cg[0]) / m.H).astype(int), 0, len(cg)-1)]).mean()
np_ = (m.npmle(m.lik(t, k, cg)) * Hk).sum(1).mean(); sc = (m.scale_mix(t, k, cg) * Hk).sum(1).mean()
print("true(table at true c) %.4f | true(MC,300) %.4f | naive %.4f | npmle %.4f | scale %.4f" % (true_all, true, naive, np_, sc))
for nb in (5, 10):
    b = np.minimum((np.argsort(np.argsort(k)) * nb) // n, nb - 1); a = np.zeros(n); s = np.zeros(n)
    for j in range(nb):
        g = b == j; a[g] = (m.npmle(m.lik(t[g], k[g], cg)) * Hk[g]).sum(1); s[g] = (m.scale_mix(t[g], k[g], cg) * Hk[g]).sum(1)
    print("k-bins %d: npmle %.4f  scale %.4f  (true %.4f)" % (nb, a.mean(), s.mean(), true_all))
