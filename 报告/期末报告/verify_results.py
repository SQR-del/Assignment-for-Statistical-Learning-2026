"""Run from this folder with Python 3. Reads bundled tables only, never modifies them."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent/'data'
def read(n):return pd.read_csv(D/(n+'.csv'))
def show(label, value): print(label, value)
def near(value, target, tol=0.00051):assert abs(value-target)<tol,(value,target)
a=read('eda');assert len(a)==602
h=json.loads((D/'label_histogram.json').read_text(encoding='utf8'))
assert h['total']==602*18211==h['pos']+h['neg']
for key in ['absolute','signed']:
    assert len(h[key]['counts'])==200 and sum(h[key]['counts'])==h['total']
assert h['below_one']==int(np.rint(a.frac_abs_lt1*18211).sum())
print('Labels, positive, negative, absolute value below 1:', h['total'],h['pos'],h['neg'],h['below_one'])
near((a.rms.nlargest(30)**2).sum()/(a.rms**2).sum(),.768)
m=read('models');zero=m[m.model=='00_全零预测'].iloc[0]
m=m[m.family!='baseline'].sort_values('objective');assert len(m)==21
for s in [m,m.head(15)]:
 print('Rank correlations, n =',len(s))
 print(s[['A','Vweak','Vall','objective','private','public']].corr(method='spearman').iloc[:4,-2:].round(4))
near(spearmanr(m.objective,m.private).statistic,.93082)
print('Model scores');print(m[['model','A','Vweak','Vall','objective','private','public']].round(4).to_string(index=False))
net=m[m.model.str.startswith('13_')].iloc[0];old=m[m.model.str.startswith('11_')].iloc[0]
print('Relative improvement of magnitude branch',1-net.objective/old.objective,1-net.private/old.private)
s=read('standard_error');assert len(s)==10
check_se=s.pivot(index='cell',columns='quintile',values='median_se')
np.testing.assert_allclose(check_se.to_numpy(),[[.63,.56,.41,.29,.19],[.61,.49,.28,.18,.13]],rtol=0,atol=.00501)
print('SE by quintile');print(s.pivot(index='cell',columns='quintile',values='median_se').round(3))
c=read('calibration');ds=['不校准','只调自由度','只调标准误','两者都调']
assert c.groupby('method').size().eq(58).all() and c.item.nunique()==15
assert np.allclose((c.calibrated-c.observed).abs(),c.abs_pp,atol=2e-8)
summ=c.groupby('method')[['abs_pp','gene_mae']].mean().loc[ds]
print(summ); gains=1-summ.iloc[-1]/summ.iloc[0]; print('Relative reduction',gains)
near(gains.abs_pp,.46587);near(gains.gene_mae,.19664)
# Paired bootstrap: sample entire drugs and retain all their measured cell types.
v=c.pivot(index=['cell','item'],columns='method',values='gene_mae')
gap=v['两者都调']-v['只调标准误']
sums=gap.groupby('item').sum();counts=gap.groupby('item').size()
freq=np.random.default_rng(20261217).multinomial(15,np.full(15,1/15),size=20000)
ci=np.quantile((freq@sums.to_numpy())/(freq@counts.to_numpy()),[.025,.975])
print('Gene MAE, both minus SE only',gap.mean(),ci)
assert np.allclose(ci,[-.019351074,.004707967],atol=1e-7)
for field in ['abs_pp','gene_mae']:
 q=c.groupby(['cell','method'])[field].mean().unstack()
 decrease=100*(1-q['两者都调']/q['不校准'])
 assert decrease.idxmax()=='CD8'
 print(field,'relative decrease (%)',decrease.round(1).to_dict())
print('Checks passed.')
