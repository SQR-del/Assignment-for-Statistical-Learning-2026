"""Build analysis tables from the saved out-of-fold results. No raw training matrices needed."""
from pathlib import Path
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
data=BASE/'row_estimates'
A=pd.read_csv(data/'anchor_backtest.csv')
T=pd.read_csv(data/'anchors.csv')
Q=pd.read_csv(data/'query_backtest.csv')
U=pd.read_csv(data/'queries.csv')
V=pd.read_csv(data/'transfer_audit.csv')
C={'B cells':'B','Myeloid cells':'髓系','NK cells':'NK','T cells CD4+':'CD4','T cells CD8+':'CD8','T regulatory cells':'Treg'}
A=A.merge(V,on=['cell_type','sm_name','rep'],validate='one_to_one',how='left')
assert A.transfer.notna().all()
def save(x,f):x.to_csv(BASE/f,encoding='utf-8-sig',index=False,float_format='%.7f')
def review():
    assert set(T.sm_name).isdisjoint(set(U.sm_name))
    assert U.id.to_list()==list(range(255)) and U.id_map_id.nunique()==255
    assert list(U.groupby('cell_type').size())==[128,127]
    assert T.groupby('cell_type').size().tolist()==[15,15]
    assert (A.rep==0).sum()==58 and (A.rep>0).sum()==1800 and len(Q)==514
    assert not A.duplicated(['cell_type','sm_name','rep']).any()
    for fn,t in [('anchor_se',T),('query_se',U)]:
        z=np.load(data/(fn+'.npz'),allow_pickle=False)
        y=z['se'].astype(float)
        assert y.shape==(len(t),18211) and np.isfinite(y).all() and (y>0).all()
        assert np.array_equal(z['sm_name'],t.sm_name) and np.array_equal(z['cell_type'],t.cell_type)
        assert len(set(z['feature']))==18211
        if 'id' in z:
            assert np.array_equal(z['id'],t.id) and np.array_equal(z['id_map_id'],t.id_map_id)
            assert np.array_equal(z['feature'],order)
        else:order=z['feature']
        for key,val in [('se_gmean',np.exp(np.log(y).mean(1))),('se_median',np.median(y,axis=1)),('se_rms',np.sqrt(np.mean(y**2,axis=1))),('se_q10',np.quantile(y,.1,axis=1)),('se_q90',np.quantile(y,.9,axis=1))]:
            np.testing.assert_allclose(val,t[key],rtol=2e-6)
    np.testing.assert_allclose(T.amp_est,T.amp_small*(1+T.mix),rtol=1e-7)
def quantiles(v):return np.quantile(v,[.025,.975]).tolist()
def anchor_stats(label,g,ct='ALL'):
    e=g[['df_only','one_ratio','ordinary','control','mix','given_se','transfer','df_true_only']].sub(g.observed,axis=0).abs()*100
    w=e.mean();zero=g.observed.abs().mean()*100
    r=dict(panel=label,cell_type=ct,n=len(g),distinct_items=g.sm_name.nunique(),unchanged=zero,**w.to_dict())
    r.update(p50_abs_mix=e.mix.median(),pct_improved_vs_df=100*(e['mix']<e['df_only']).mean(),
       retained_pct_vs_unchanged=100*(zero-w['mix'])/(zero-w.given_se),retained_pct_vs_df=100*(w.df_only-w['mix'])/(w.df_only-w.given_se))
    if ct=='ALL':
        s=(e.mix-e.df_only).groupby(g.sm_name).agg(['sum','size'])
        i=np.random.default_rng(1626).integers(len(s),size=(8000,len(s)))
        r['lo'],r['hi']=quantiles(s['sum'].to_numpy()[i].sum(1)/s['size'].to_numpy()[i].sum(1))
    return r
def make():
    review()
    groups=[('fixed',A[A.rep==0]),('random',A[A.rep>0]),('all',A)]+[(k,A[A.band==k]) for k in ['strong','mid','weak']]
    summary=[];med=[]
    for label,g in groups:
        summary.append(anchor_stats(label,g))
        for ct,sub in g.groupby('cell_type'):
            summary.append(anchor_stats(label,sub,ct))
            med.append(dict(panel=label,cell_type=ct,n=len(sub),**(100*sub[['df_only','one_ratio','mix','given_se','observed']].median()).to_dict()))
    save(pd.DataFrame(summary),'row_estimates/anchor_metrics.csv')
    save(pd.DataFrame(med),'row_estimates/anchor_group_medians.csv')
    qt=[]
    for k in ['old','center','raw','common','batch','pred']:
        qm=Q.groupby('cell_type')[[k+'_mae',k+'_mgerr',k+'_logrmse']].mean().mean().values
        qt.append(dict(method=k,log_se_mae=qm[0],gmean_mape=100*qm[1],log_se_row_rmse=qm[2]))
    save(pd.DataFrame(qt),'row_estimates/query_metrics.csv')
    diag=[]
    for c,g in Q.groupby('cell_type'):
        diag.append(dict(cell_type=c,n=len(g),GM_MAPE=100*g.pred_mgerr.mean(),log_se_mae=g.pred_mae.mean(),
           rho=spearmanr(g.est_gmean,g.obs_gmean).statistic,sd_ratio=np.log(g.est_gmean).std()/np.log(g.obs_gmean).std(),
           p90_abs_pct_err=100*g.pred_mgerr.quantile(.9)))
    save(pd.DataFrame(diag),'row_estimates/query_by_group.csv')
    ci=[]
    for k in ['old','center','common']:
        for kind,mult in [('_mae',1),('_mgerr',100)]:
            h=((Q['pred'+kind]-Q[k+kind])*mult).groupby([Q.sm_name,Q.cell_type]).mean().unstack().to_numpy()
            i=np.random.default_rng(2026).integers(len(h),size=(8000,len(h)))
            l,u=quantiles(np.nanmean(h[i],axis=1).mean(axis=1))
            ci.append(dict(contrast='pred-'+k,metric='log_se_mae' if mult==1 else 'GM_MAPE_pp',mean=np.nanmean(h,axis=0).mean(),lo=l,hi=u))
    save(pd.DataFrame(ci),'row_estimates/query_paired_intervals.csv')
    num={s:'A%02d'%(i+1) for i,s in enumerate(sorted(set(T.sm_name)))}
    weak={'weak':'弱','mid':'中间','strong':'强'}
    at=pd.DataFrame({'矩阵行号_从0起':np.arange(len(T)),'组别':T.cell_type.map(C),'锚点编号':T.sm_name.map(num),'可见重复数':T.wells,'分组':T.band.map(weak),'已知行幅度':T.amp_small,'全样本幅度估计':T.amp_est,'幅度变化估计_pct':100*T.mix,'仅换自由度_pct':100*T.df_only,'仅换标准误_pct':100*T.se_only,'仅用普通样本外推_pct':100*T.ordinary,'仅用空白对照外推_pct':100*T.control,'情景方向一致':np.where((T[['mix','ordinary','control']].min(axis=1)>0)|(T[['mix','ordinary','control']].max(axis=1)<0),'是','否'),'原SE几何均值':T.se_small_gmean,'估计SE几何均值':T.se_gmean,'估计SE中位数':T.se_median,'SE行内P10':T.se_q10,'SE行内P90':T.se_q90,'估计自由度':T.df_forecast,'原始标识':T.sm_name})
    ut=pd.DataFrame({'提交ID_矩阵行号':U.id,'原始id_map_id':U.id_map_id,'组别':U.cell_type.map(C),'估计SE几何均值':U.se_gmean,'相对本组典型值变化_pct':100*(U.relative_to_typical-1),'本组典型SE几何均值':U.typical_gmean,'行内SE中位数':U.se_median,'行内SE_P10':U.se_q10,'行内SE_P90':U.se_q90,'去掉一个来源_最低':U.drop1_min,'去掉一个来源_最高':U.drop1_max,'仅用普通样本外推':U.gmean_ordinary,'仅用空白对照外推':U.gmean_control,'可用来源组数':U.source_n,'原始标识':U.sm_name})
    save(at,'row_estimates/锚点幅度变化_30行.csv');save(ut,'row_estimates/未测标准误_255行.csv')
    print('verified',len(T),len(U),len(A),len(Q));print(pd.DataFrame(qt).round(6).to_string(index=False))
    print(pd.DataFrame(diag).round(6).to_string(index=False));print(pd.DataFrame(ci).round(6).to_string(index=False))
    print('paired rho',spearmanr(*U.pivot(index='sm_name',columns='cell_type',values='se_gmean').dropna().values.T).statistic)
    return at,ut
if __name__=='__main__':make()
