"""Recompute results for sections 5 and 6 using the aggregate CSV files only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent/'data'
def read(s):return pd.read_csv(D/(s+'.csv'))
def check(x,v,tol=.000501):
    assert np.allclose(x,v,atol=tol,rtol=0),(x,v)

p=read('placebo')
assert p.groupby('cell').size().eq(100).all()
print('Control splits',p.groupby('cell').rmse_to_zero.agg(['mean','std']).round(5))
n=read('noise')
assert n.combo.nunique()==len(n)==514
eligible=n.scope=='eligible'
assert n.scope.value_counts().to_dict()=={'eligible':451,'sparse':39,'missing':24}
assert (n.wells.lt(3)==n.scope.eq('missing')).all()
# The cutoffs are the two tertiles of the 495 eligible reference combinations.
cuts=[0.36379405395963105,0.526072429810317]
order=['weak','mid','strong']
bins=pd.cut(n.source_ms,[-np.inf,*cuts,np.inf],labels=order)
assert n.strength_bin.eq(bins).all()
assert n.sampling.notna().eq(eligible).all() and n.control.notna().all()
n['gain']=n.err_zero-n.err_model
n['gap']=n.err_model-n.control
n['improved']=n.gain>0
grp=n.groupby('strength_bin')
means=grp[['control','err_zero','err_model','gap','gain']].mean().loc[order]
totals=grp[['gain','improved']].sum().loc[order]
totals['share']=totals.gain/n.gain.sum()
assert grp.size().loc[order].tolist()==[146,171,197]
check(means,[[.614,.617,.615,.001,.002],[.639,.704,.666,.027,.038],[.805,1.557,1.366,.560,.192]])
check(n[['control','err_zero','err_model','gap','gain']].mean(),[.696,1.007,.920,.224,.087])
check(totals.share,[.007,.147,.846])
check(totals.gain,[.30,6.56,37.78],.005)
assert totals.improved.tolist()==[93,124,122]
check(n.gain.sum(),44.65,.005)
print('Tables 5 and 6, full protocol A',means,totals,sep='\n')
check(spearmanr(n.err_zero,n.err_model).statistic,.918)
g=n[eligible]
check(g.sampling.mean(),.476)
check(g.groupby('cell').sampling.mean().loc[['NK cells','T cells CD4+','T cells CD8+','T regulatory cells']],
      [.518,.508,.430,.432])
assert g.strength_bin.value_counts().to_dict()=={'weak':144,'mid':157,'strong':150}
check(g.groupby('strength_bin')[['control','err_model']].mean().loc[order],[[.613,.614],[.616,.628],[.693,1.065]])
overlap=n[~eligible & n.strength_bin.eq('strong')]
assert len(overlap)==47
check(overlap.gain.sum(),34.63,.005)
largest=n.loc[n.gain.idxmax()]
assert largest.strength_bin=='strong'
check([largest.err_zero,largest.err_model,largest.gain],[8.972,1.629,7.343])
print('By coverage',n.groupby(eligible)[['err_zero','err_model','gain']].mean().round(6))
check(n[~eligible].gain.sum()/n.gain.sum(),.848294)
assert n.gain.gt(0).sum()==339 and n.loc[~eligible,'gain'].gt(0).sum()==40
weak=read('weak24')
assert len(weak)==24
wk=weak.groupby('cell_type')[['zero','zs_level','blend_v2']].mean()
wk['gap']=wk.blend_v2-wk.zs_level
print('Target cells, weak anchors',wk)
check(wk,[[.865,.704,.757,.054],[1.538,.798,1.272,.473]])

q=read('specificity')
assert len(q)==480 and q.groupby('idx').size().eq(4).all()
rho=spearmanr(q.Z,q.spec).statistic
test=read('expression_test').iloc[0]
check(rho,test.obs,1e-7)
print('Expression Spearman, stored annotation permutation p:',rho,test.p_two)
hit=sum(s.Z.idxmax()==s.spec.idxmax() for _,s in q.groupby('idx'))
assert hit==29
wide=q[q.spread>=1]
assert wide.idx.nunique()==46
check(spearmanr(wide.Z,wide.spec).statistic,.024)
# Resample drug identifiers, keeping all four cell types together.
matrix=lambda key:q.pivot(index='boot_order',columns='cell_type',values=key).to_numpy()
Z=matrix('Z');Y=matrix('spec')
rng=np.random.default_rng(0)
b=[spearmanr(Z[i].ravel(),Y[i].ravel()).statistic for i in rng.choice(120,(2000,120),replace=True)]
ci=np.quantile(b,[.025,.975]);check(ci,[-.052,.056],.0006);print('Drug bootstrap:',ci)

p=read('pairs')
a,b=p.a.to_numpy(),p.b.to_numpy()
assert np.array_equal([a,b],np.triu_indices(120,1))
codes=p.group.map({'same_moa':0,'shared_target':1,'unrelated':2}).to_numpy()
labels=np.zeros((120,120),dtype=np.int8)
labels[a,b]=labels[b,a]=codes
numbers=np.bincount(codes)
assert numbers.tolist()==[28,66,7046]
cs=p.cos.to_numpy()
def contrasts(idx):
    m=np.bincount(idx,weights=cs,minlength=3)/numbers
    return m[0]-m[1],m[1]-m[2]
means=np.bincount(codes,weights=cs)/numbers
check(means,[.191,.044,.030])
obs=contrasts(codes)
rng=np.random.default_rng(20261204)
null=np.array([contrasts(labels[ix[a],ix[b]]) for ix in (rng.permutation(120) for _ in range(10000))])
p1=(1+np.sum(null[:,0]>=obs[0]))/10001
p2=min(1,2*(1+min(np.sum(null[:,1]>=obs[1]),np.sum(null[:,1]<=obs[1])))/10001)
check([p1,p2],[.002,.5913],.0001)
print('Similarities, differences, permutation p:',means,obs,p1,p2)
p=read('paircheck')
val=p.loc[p.chosen,'cos'].item()
assert len(p)==78 and 1+(p.cos>val).sum()==34
check(val,.018)
e=read('case_expression').set_index('cell').log_cpm
print('Case expression, cosine and rank:',e['Myeloid cells'],e.drop('Myeloid cells').agg(['min','max']).to_dict(),val,1+(p.cos>val).sum())
groups=read("errors_by_strength")
assert len(groups)==21
assert (groups.strong>groups[["weak","mid"]].max(axis=1)).all()
assert groups.loc[groups.strong.idxmin(),"model"].startswith("18_")
w=read("weights")
assert len(w)==53
grid=w.filter(regex=r"^w[0-9]").mean()
selected=float(grid.idxmin()[1:])
assert selected==.2
check(grid[["w0.2","w0.3"]],[1.2004975,1.2005468],.000000051)
print("Selection on 53 combinations:",grid.round(7).to_dict())
t=read("transfer")
assert len(t)==16 and t.selected_w.eq(selected).all()
assert t.item.nunique()==8 and t.drop_duplicates("item").same_mode.sum()==2
assert set(t.loc[t.same_mode,"item"])=={"D1","D2"}
assert (t.groupby("item").size()==2).all()
t["gain"]=t.base-t.corrected
assert t.groupby("cell").gain.apply(lambda x:(x>0).sum()).tolist()==[6,3]
assert (t.base>t.corrected_w03).sum()==9 and (t.base>t.corrected_w05).sum()==6
cols=["base","corrected","corrected_w03","corrected_w05"]
print("Table 7, weights 0, .2, .3, .5",t.groupby("cell")[cols].mean(),t[cols].mean())
check(t.groupby("cell")[cols].mean(),[[1.714,1.475,1.378,1.272],[2.761,2.902,2.997,3.223]])
check(t[cols].mean(),[2.237,2.189,2.188,2.247])
rem=t[~((t.cell=="B cells")&t.same_mode)]
check(rem[["base","corrected"]].mean(),[2.065,2.140])
other=t[~t.same_mode]
assert len(other)==12
check(other[["base","corrected"]].mean(),[1.609,1.626])
check(t[t.item=="D2"].set_index("cell").loc[["B cells","Myeloid cells"],"gain"],[.965,-.869])
# For a fixed residual direction, squared error is a quadratic in the weight.
u=(t.corrected_w03**2-t.base**2)/.3
v=(t.corrected_w05**2-t.base**2)/.5
check(t.corrected**2,t.base**2+selected*(u+(selected-.3)*(v-u)/.2),1e-9)
print("Figure 10 gains (base minus corrected):")
print(t.pivot(index="item",columns="cell",values="gain").round(4))
print("All checks for sections 5 and 6 passed.")
