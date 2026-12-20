"""Sensitivity test. Held-out whole groups; source-only fitting of a calibration of log SE."""
from anchor_check import *
from sklearn.ensemble import HistGradientBoostingRegressor
def design(s,j):
    a=s['se'][j];b=s['b'][j];t=s['t'][j]
    mix=np.log(a/s['mix'][j])
    alt1=np.log(a/s['ordinary'][j])
    alt2=np.log(a/s['control'][j])
    y=abs(s['y'][j])
    const=lambda x:np.full_like(a,x)
    return np.column_stack([mix,alt1,alt2,alt1-alt2,np.log(a),np.log(np.median(s['se'],axis=0)),np.log(a/np.median(s['se'],axis=0)),np.log1p(abs(t)),np.sign(t)*np.log1p(abs(t)),const(np.median(mix)),const(np.median(alt1-alt2)),const(np.quantile(mix,.9)-np.quantile(mix,.1)),const(np.log(rows(y))),const(s['wells'][j])]).astype('f4')
samples={};rng=np.random.default_rng(112)
for ct in truth:
    F=full(ct)
    xs=[];ys=[];ws=[]
    for rep in range(1,31):
        s=panel(ct,rep)
        for j,n in enumerate(s['names']):
            x=design(s,j)
            item=np.log(s['se'][j]/F['se'][F['names'].index(n)])
            # Stratify the numerical approximation of the loss; both selection rules use small-fit data only.
            w=abs(s['y'][j])**2;w=w/w.sum()
            u=rng.choice(ng,320,replace=True,p=.5*w+.5/ng)
            xs.append(x[u]);ys.append(item[u]);ws.extend([1.0]*len(u))
    samples[ct]=np.vstack(xs),np.clip(np.hstack(ys),-.9,.9)
print('fitting completed data')
res=pd.read_csv(out/'anchor_backtest.csv')
pred=[]
for ct in cts:
    train=[c for c in truth if c!=ct]
    model=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.10,max_iter=50,max_leaf_nodes=12,l2_regularization=1,min_samples_leaf=150,early_stopping=False,random_state=871)
    model.fit(np.vstack([samples[c][0] for c in train]),np.hstack([samples[c][1] for c in train]))
    for rep in range(31 if ct in truth else 1):
        s=panel(ct,rep)
        k=np.stack([model.predict(design(s,j)) for j in range(len(s['names']))])
        pr=s['se']*np.exp(-k)
        p=change(s['y'],pr,s['nu_mix'],s['b'])
        pred.append(pd.DataFrame(dict(cell_type=ct,sm_name=s['names'],rep=rep,transfer=p)))
    print('done',ct,flush=True)
r=pd.concat(pred)
write(r,'transfer_audit.csv')
f=res.merge(r,on=['cell_type','sm_name','rep'],validate='one_to_one')
for z in [f[f.rep==0],f[f.rep>0],f[f.band=='strong'],f[f.band=='weak']]:
    print('n',len(z))
    print((z[['mix','transfer','df_only']].sub(z.observed,axis=0).abs().mean()*100).round(3).to_dict())
    print((z.groupby('cell_type')[['mix','transfer','observed']].median()*100).round(3).to_string())
