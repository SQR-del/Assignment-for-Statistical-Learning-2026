"""Predict SE profiles for the unmeasured rows; the full target SE enters scoring only."""
from anchor_check import *
def unmeasured(method='mix'):
    # Each source is represented by its per-feature departure from its own typical query.
    # The target can only be represented by its visible panel.
    data={}; deviations={}; settings={}
    for ct in truth:
        z=full(ct)
        logse=np.log(z['se'])
        qidx=[z['names'].index(n) for n in qo if n in z['names']]
        center=np.median(logse[qidx],axis=0)
        deviations[ct]={n:(logse[j]-center).astype('f4') for j,n in enumerate(z['names']) if n in qo}
        data[ct]=z
    def signal(sources,names):
        return np.stack([np.median([deviations[c][n] for c in sources if n in deviations[c]],axis=0) for n in names]).astype(float)
    def calc_alpha(src):
        num=den=0.
        for t in src:
            x=signal([c for c in src if c!=t],list(deviations[t]))
            z=np.stack(list(deviations[t].values()))
            num+=np.sum(x*z)
            den+=np.sum(x*x)
        return float(np.clip(num/den,0,1))
    # Sensitivity check ONLY (batch_shift). Estimate the row offset separately. Predictors use the target's blank controls
    # on the same plate/row as the query, and only other types' measured query wells.
    # Never pass the held-out type's other measurements to an inner model.
    samples=pd.read_csv(Q/'cache_official'/'samples.csv')
    refs={};depths={};loc={}
    for ct in cts:
        sub=samples[(samples.cell_type==ct)&(samples.sm_name=='Dimethyl Sulfoxide')]
        ref=np.log(sub[['lib_size','n_cells']].values)
        ref-=np.median(ref,axis=0)
        refs[ct]=dict(zip(zip(sub.plate_name,sub.row),ref))
    for ct in truth:
        sub=samples[(samples.cell_type==ct)&(samples.sm_name.isin(qo))]
        md=np.median(np.log(sub[['lib_size','n_cells']].values),axis=0)
        depths[ct]={};loc[ct]={}
        for nm,g in sub.groupby('sm_name'):
            xx=np.log(g[['lib_size','n_cells']].values)-md
            depths[ct][nm]=np.r_[xx.mean(axis=0),np.log(3/len(g))]
            loc[ct][nm]=set(zip(g.plate_name,g.row))
    def rowfeat(ct,src,names):
        features=[]
        for nm in names:
            use=[c for c in src if nm in deviations[c]]
            places=set.union(*(loc[c][nm] for c in use))
            dms=np.array([refs[ct][q] for q in sorted(places) if q in refs[ct]])
            diff=np.array([deviations[c][nm].mean() for c in use])
            depths_m=np.median([depths[c][nm] for c in use],axis=0)
            features.append(np.r_[np.median(diff),depths_m,dms.mean(axis=0) if len(dms) else [0.,0.]])
        x=np.array(features)
        return x-np.median(x,axis=0)
    def predict_row(ct,src,names):
        # Other-group cross-fits, predictors and target centered within type.
        xx=[];yy=[]
        for c in src:
            ns=sorted(deviations[c])
            xx.append(rowfeat(c,[q for q in src if q!=c],ns))
            tar=np.array([deviations[c][nm].mean() for nm in ns])
            yy.append(tar-np.median(tar))
        x=np.vstack(xx);y=np.hstack(yy)
        scale=np.maximum(np.sqrt((x**2).mean(0)),1e-8);x/=scale
        a=np.linalg.solve(x.T@x+np.eye(x.shape[1])*len(y)*0.1,x.T@y)
        z=rowfeat(ct,src,names)@ (a/scale)
        z-=np.median(z)
        return z
    aligned={c:panel(c,0) for c in cts}
    def custom_delta(ct,src,names,alpha,X):
        # Estimate type-specific transfer from matched small-panel residual profiles.
        # For a missing source/anchor use that source's typical profile (zero deviation).
        from scipy.optimize import nnls
        def delta(c):
            sm=aligned[c]
            logse=np.log(sm['se'])
            return dict(zip(sm['names'],logse-np.median(logse,axis=0)))
        ft=delta(ct); fs=[delta(c) for c in src];k=len(src)
        t=np.vstack([ft[d] for d in ft])
        x=np.stack([np.vstack([deltas.get(d,np.zeros(ng)) for d in ft]) for deltas in fs],axis=2)
        xx=x.reshape(-1,k); y=t.ravel()
        prior=alpha*np.ones(k)/k
        pen=np.sqrt(np.sum(xx*xx)/k)
        w=nnls(np.vstack([xx,pen*np.eye(k)]),np.r_[y,pen*prior])[0]
        # Use the learned weights for the identity of sources, retaining shrinkage strength.
        w=w/w.sum() if w.sum()>0 else np.ones(k)/k
        zz=np.stack([np.average([deviations[c][nm] for c in src if nm in deviations[c]],axis=0,weights=[max(1.e-12,w[j]) for j,c in enumerate(src) if nm in deviations[c]]) for nm in names])
        print(ct,'weights',np.round(w,3))
        return alpha*zz,w
    outputs=[];predictions=[];truthcheck=[];params=[]
    for ct in cts:
        s=panel(ct,0)
        src=[c for c in truth if c!=ct]
        alpha=calc_alpha(src)
        if ct in target:
            ids=test[test.cell_type==ct].copy();names=ids.sm_name.tolist()
        else:
            names=[n for n in qo if n in deviations[ct]]
        X=signal(src,names)
        nv=len(names)
        def typical(key):
            return np.broadcast_to(np.median(np.log(s[key]),axis=0),X.shape)
        center=typical(method)
        offset=predict_row(ct,src,names)
        specific,wt=custom_delta(ct,src,names,alpha,X)
        shift=specific
        params.extend(dict(cell_type=ct,source=name,weight=w,attenuation=alpha) for name,w in zip(src,wt))
        batch_shift=alpha*(X-X.mean(1,keepdims=True))+offset[:,None]
        proposal=center+shift
        # The spread among source groups is a diagnostic, not a confidence interval.
        nsrc=np.array([sum(n in deviations[c] for c in src) for n in names])
        rawSpread=np.array([np.std([np.mean(deviations[c][n]) for c in src if n in deviations[c]]) for n in names])
        pred=np.exp(proposal)
        if ct in target:
            ids['common_gmean']=np.exp((center+alpha*X).mean(1))
            ids['batch_gmean']=np.exp((center+batch_shift).mean(1))
            leave=[]
            for ct_remove in src:
                sub=[c for c in src if c!=ct_remove]
                vec,_=custom_delta(ct,sub,names,calc_alpha(sub),signal(sub,names))
                leave.append(np.exp((center+vec).mean(1)))
            ids['drop1_min']=np.min(leave,axis=0)
            ids['drop1_max']=np.max(leave,axis=0)
            ids['source_n']=nsrc;ids['transfer_weight']=alpha
            ids['source_log_sd']=rawSpread
            ids['typical_gmean']=np.exp(center.mean(1))
            for key,val in stats_se(pred).items():ids[key]=val
            ids['relative_to_typical']=ids.se_gmean/ids.typical_gmean
            ids['df_forecast']=s['nu_'+method]
            for which in ('control','ordinary','mix'):
                if which in s: ids['gmean_'+which]=np.exp((typical(which)+shift).mean(1))
            outputs.append(ids);predictions.append(pred.astype('f4'))
        else:
            F=data[ct];j=[F['names'].index(n) for n in names]
            true=np.log(F['se'][j])
            r=pd.DataFrame(dict(cell_type=ct,sm_name=names,transfer_weight=alpha,n_source=nsrc,source_log_sd=rawSpread,
                obs_med=np.exp(np.median(true,axis=1)),obs_gmean=np.exp(true.mean(1)),est_med=np.median(pred,axis=1),est_gmean=np.exp(proposal.mean(1))))
            for name,e in [('old',typical('se')),('center',center),('raw',center+X),('batch',center+batch_shift),('common',center+alpha*X),('pred',proposal)]:
                r[name+'_mae']=abs(e-true).mean(1)
                r[name+'_mgerr']=abs(np.exp((e-true).mean(1))-1)
                r[name+'_logrmse']=rows(e-true)
            r['common_gmean']=np.exp((center+alpha*X).mean(1))
            r['batch_gmean']=np.exp((center+batch_shift).mean(1));r['typical_gmean']=np.exp(center.mean(1))
            r['full_wells']=F['wells'][j]
            r['old_gmean']=np.exp(typical('se').mean(1))
            r['obs_q10']=np.exp(np.quantile(true,.10,axis=1));r['obs_q90']=np.exp(np.quantile(true,.90,axis=1))
            r['est_q10']=np.exp(np.quantile(proposal,.10,axis=1));r['est_q90']=np.exp(np.quantile(proposal,.90,axis=1))
            truthcheck.append(r)
    d=pd.concat(truthcheck,ignore_index=True)
    f=pd.concat(outputs,ignore_index=True)
    print('row counts and ID check',len(d),d.groupby('cell_type').size().to_list(),len(f),list(f.id[:8]))
    ind=np.argsort(f.id.to_numpy());predictions=[np.vstack(predictions)[ind]]
    f=f.iloc[ind].reset_index(drop=True)
    assert len(d)==514 and len(f)==255 and list(f.id)==list(range(255))
    assert (f[['id','cell_type','sm_name']].to_numpy()==test[['id','cell_type','sm_name']].to_numpy()).all()
    print('query',method)
    met=[k for k in d if k.endswith(('mae','mgerr','logrmse'))]
    print(d.groupby('cell_type')[['transfer_weight']+met].mean().round(5).to_string())
    print('query macro',d.groupby('cell_type')[met].mean().mean().round(6).to_dict())
    for c,g in d.groupby('cell_type'):
        print(c,'rho-common',spearmanr(g.obs_gmean,g.common_gmean).statistic,'rho-gm',spearmanr(g.obs_gmean,g.est_gmean).statistic,'rho-med',spearmanr(g.obs_med,g.est_med).statistic,'gmean p10/p50/p90 real vs ours',np.round(g[['obs_gmean','est_gmean']].quantile([.1,.5,.9]).values,4).tolist())
    print(f.groupby('cell_type')[['transfer_weight','se_gmean','se_median','se_q10','se_q90']].agg(['min','median','max']).round(5).to_string())
    write(pd.DataFrame(params),'transfer_weights.csv')
    write(f,'queries.csv');write(d,'query_backtest.csv')
    np.savez_compressed(out/'query_se.npz',se=np.vstack(predictions),id=f.id.to_numpy(),id_map_id=f.id_map_id.to_numpy(),cell_type=np.array(f.cell_type.tolist()),sm_name=np.array(f.sm_name.tolist()),feature=np.asarray(G))
    return d,f

if __name__=='__main__':
    unmeasured()
