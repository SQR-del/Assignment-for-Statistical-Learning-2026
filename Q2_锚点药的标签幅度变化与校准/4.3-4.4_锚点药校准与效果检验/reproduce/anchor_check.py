"""All estimates are predictions of the fitted contrast SE, not noise floors."""
from pathlib import Path
import os, sys, json, numpy as np, pandas as pd
from scipy.special import stdtr, betaln, hyp2f1
from scipy.stats import spearmanr
Q=Path(os.environ['QROOT'])
D=Q.parents[1]/'data'
A=Path('features')
out=Path('row_estimates');out.mkdir(exist_ok=True)
G=(Q/'cache_official/genes_de_train_order.txt').read_text().splitlines()
ng=len(G);assert ng==18211
PC=('Belinostat','Dabrafenib')
anc=sorted((Q/'cache_official/anchors.txt').read_text().splitlines())
test=pd.read_csv(D/'id_map.csv').rename(columns={'id':'id_map_id'}).sort_values(['cell_type','sm_name']).reset_index(drop=True)
test.insert(0,'id',np.arange(len(test)))
assert list(test.groupby('cell_type').size())==[128,127]
qo=sorted(set(test.sm_name)); assert len(qo)==129 and len(set(qo)&set(anc))==0
cts=['NK cells','T cells CD4+','T cells CD8+','T regulatory cells','B cells','Myeloid cells']
truth=cts[:4]; target=cts[4:]
def tag(s):return ''.join(c if c.isalnum() else '_' for c in s)
def rows(X):return np.sqrt(np.mean(X*X,axis=-1))
def trans(t,df):
    u=np.abs(t)
    p=stdtr(float(df),-u)*2
    bad=p<1e-270
    z=-np.log10(np.maximum(p,1e-300))
    if np.any(bad):
        v=df/(df+u[bad]**2);a=df/2
        z[bad]=-(a*np.log(v)-np.log(a)-betaln(a,.5)+np.log(hyp2f1(a,.5,a+1,v)))/np.log(10)
    return np.sign(t)*z
def fit(path):
    x=pd.read_csv(path/'compounds.csv')
    alln=x.sm_name.tolist()
    idx=[i for i,n in enumerate(alln) if n not in PC]
    names=[alln[i] for i in idx]
    def load(f):return np.fromfile(path/(f+'.f32'),'<f4').reshape(len(x),ng)[idx].astype(float)
    se=load('su')*np.sqrt(np.fromfile(path/'s2post.f32','<f4').astype(float))
    return dict(names=names,ix=idx,n=len(x),df=float(pd.read_csv(path/'scalars.csv').df_total.iloc[0]),
                se=se,b=load('coef'),t=load('t'),y=load('slp'),wells=x.wells.to_numpy()[idx])
def panel(ct,rep):
    path=Q/'sim'/tag(ct)/('small_r%02d'%rep) if ct in truth else Q/'official_fit'/tag(ct)
    f=fit(path)
    prefix=tag(ct)+'_r%02d'%rep
    stats=pd.read_csv(A/(prefix+'.csv')).set_index('method')
    for scenario in ['ordinary','mix','control']:
        f[scenario]=np.fromfile(A/(prefix+'_'+scenario+'.f32'),'<f4').reshape(f['n'],ng)[f['ix']].astype(float)
        bad=~np.isfinite(f[scenario])|(f[scenario]<=0)
        if bad.any():
            print('unestimable: small SE retained',ct,rep,scenario,int(bad.sum()),flush=True)
            f[scenario][bad]=f['se'][bad]
        f['nu_'+scenario]=float(stats.loc[scenario,'nu'])
    if rep==0:
        replay=np.fromfile(A/(prefix+'_replay.f32'),'<f4').reshape(f['n'],ng)[f['ix']]
        assert np.max(abs(np.log(replay/f['se'])))<1e-5
    return f
def full(ct):
    assert ct in truth
    return fit(Q/'sim'/tag(ct)/'full')
def write(df,name):df.to_csv(out/name,index=False,encoding='utf-8-sig',float_format='%.10g')
def stats_se(se):
    assert np.all((se>0)&np.isfinite(se))
    return dict(se_gmean=np.exp(np.log(se).mean(1)),se_q10=np.quantile(se,.10,axis=1),se_median=np.median(se,axis=1),
        se_q90=np.quantile(se,.90,axis=1),se_rms=rows(se))
def raw_band(ct,a):
    return np.where(a<.8,'weak',np.where(((a>1.5)&(a<=3)) if ct=='T cells CD8+' else a>3,'strong','mid'))
def change(y,se,nu,b):return rows(trans(b/se,nu))/rows(y)-1
def make_anchor(ct,rep,s):
    base=rows(s['y'])
    r=pd.DataFrame(dict(cell_type=ct,rep=rep,sm_name=s['names'],wells=s['wells'],amp_small=base,
        df_small=s['df'],df_forecast=s['nu_mix'],band=raw_band(ct,base),**stats_se(s['mix'])))
    r['df_ordinary']=s['nu_ordinary'];r['df_control']=s['nu_control']
    r['df_only']=change(s['y'],s['se'],s['nu_mix'],s['b'])
    for key in ['ordinary','mix','control']:
        r[key]=change(s['y'],s[key],s['nu_'+key],s['b'])
        r[key+'_ratio']=np.median(s['se']/s[key],axis=1)
    # Check whether local SE profiles add value beyond one number per row.
    r['one_ratio']=change(s['y'],s['se']/r.mix_ratio.to_numpy()[:,None],s['nu_mix'],s['b'])
    r['se_only']=change(s['y'],s['mix'],s['df'],s['b'])
    r['amp_est']=base*(1+r.mix)
    r['se_small_gmean']=np.exp(np.log(s['se']).mean(1))
    r['se_small_median']=np.median(s['se'],axis=1)
    return r
def eval_anchor(r,s,F):
    j=[F['names'].index(n) for n in s['names']]
    r['observed']=rows(F['y'][j])/rows(s['y'])-1
    r['given_se']=change(s['y'],F['se'][j],F['df'],s['b'])
    r['df_true_only']=change(s['y'],s['se'],F['df'],s['b'])
    r['err_se_base']=abs(np.log(s['se']/F['se'][j])).mean(1)
    for met in ['ordinary','mix','control']:r['err_se_'+met]=abs(np.log(s[met]/F['se'][j])).mean(1)
    return r
def reportA(d):
    d=d.copy();d['unchanged']=0.
    ms=['unchanged','df_only','one_ratio','ordinary','control','mix','given_se','observed']
    for name,sub in [('actual-anchor',d[d.rep==0]),('all',d),('strong',d[d.band=='strong']),('weak',d[d.band=='weak']),('mid',d[d.band=='mid'])]:
        print(name,len(sub))
        z=sub.groupby('cell_type')[ms].median()
        print((z*100).round(2).to_string())
        print('groupMedErr', (z.sub(z.observed,axis=0).abs().mean()*100).round(2).tolist())
        print('rowMAE', (sub[ms].sub(sub.observed,axis=0).abs().mean()*100).round(2).tolist())
        print('abslogSE',sub[['err_se_base','err_se_ordinary','err_se_control','err_se_mix']].mean().round(4).tolist())
        if name=='actual-anchor':print('rowMAE by group',sub[ms].sub(sub.observed,axis=0).abs().groupby(sub.cell_type).mean().round(4).to_string())
def anchors(nrep=31):
    l=[];targets=[];seall=[]
    for ct in target+truth:
        if ct in truth:F=full(ct)
        for rep in range(nrep if ct in truth else 1):
            s=panel(ct,rep)
            r=make_anchor(ct,rep,s)
            if ct in truth:
                l.append(eval_anchor(r,s,F))
            else:
                targets.append(r);seall.append(s['mix'].astype('f4'))
    res=pd.concat(l,ignore_index=True);ta=pd.concat(targets,ignore_index=True)
    print('TARGET',ta.groupby('cell_type')[['df_forecast','df_only','one_ratio','ordinary','mix']].median().to_string())

    reportA(res)
    if nrep==31:
        assert len(res[res.rep==0])==58 and len(res)==1858 and len(ta)==30
        write(res,'anchor_backtest.csv');write(ta,'anchors.csv')
        np.savez_compressed(out/'anchor_se.npz',se=np.vstack(seall),cell_type=np.array(ta.cell_type.tolist()),sm_name=np.array(ta.sm_name.tolist()),feature=np.array(G))
    return res,ta

if __name__=='__main__':anchors()
