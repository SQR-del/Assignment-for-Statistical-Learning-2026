"""Refresh the aggregate tables for questions 3 and 4 from the project folder."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
D=HERE/'data'
D.mkdir(exist_ok=True)
Q=ROOT/'Q3_实验噪声与预测误差'
RESULTS=Q/'5.2-5.3_预测误差与全零基线比较/results'
T=ROOT/'Q4_靶点表达、作用方式与细胞特异性响应'
CTRL=Q/'5.1b_对照孔重分组/results'
MODELS=ROOT/'Q1_跨细胞预测模型/模型'
def save(df,name):
    df.to_csv(D/(name+'.csv'),index=False,float_format='%.14g')

def read_scores(name):
    a=pd.read_csv(MODELS/name/'rows.csv')
    return a[a.proto=='A'][['name','row','err']]

base=read_scores('基线模型/00_全零预测')
pred=read_scores('3.4_模型融合与评测结果/15_融合模型')
a=base.merge(pred,on=['name','row'],suffixes=('_zero','_model'),validate='one_to_one')
z=pd.read_csv(RESULTS/'stage4_protoA_preds_v2.csv').query("variant=='blend_v2'").copy()
z['cos']=z.ip/np.sqrt(z.ms_y*z.ms_pred)
z['optimal']=np.sqrt(z.ms_y-z.ip**2/z.ms_pred)
a=a.merge(z[['row','name','sm_name','cos','optimal']],on=['name','row'],validate='one_to_one')
# Within-well resampling is available for 451 combinations. Control estimates
# and the other cell types' responses are available for all 514 predictions.
f=pd.read_csv(RESULTS/'stage3_v2_rows.csv').rename(columns={'cmp':'sm_name'})
a=a.merge(f[['name','row','sm_name','D_floor','strength_bin']],how='left',
          on=['name','row','sm_name'],validate='one_to_one')
control=pd.read_csv(CTRL/'floor_by_row.csv').rename(columns={'cell_type':'name'})
a=a.merge(control[['name','sm_name','floor_revised']],on=['name','sm_name'],validate='one_to_one')
wells=pd.read_csv(Q/'00_实验设计/results/cells_per_drug.csv').rename(columns={'cell_type':'name'})
a=a.merge(wells[['name','sm_name','wells']],on=['name','sm_name'],validate='one_to_one')
a['item']=pd.factorize(a.sm_name,sort=True)[0]+1
a['scope']=np.where(a.D_floor.notna(),'eligible',np.where(a.wells<3,'missing','sparse'))

# Apply the original tertile cutoffs from 17_summarise.py to the full protocol A set.
r=pd.read_csv(Q/'5.1a_孔内重抽样/results/stage1_rows.csv')
r=r[r.cell_type.isin(a.name.unique())]
ms=r.pivot(index='sm_name',columns='cell_type',values='label_ms')
cuts=r.loc[r.in_scope,'strength_other'].quantile([1/3,2/3]).to_numpy()
a['source_ms']=[ms.loc[drug].drop(cell).mean() for drug,cell in zip(a.sm_name,a.name)]
labels=pd.cut(a.source_ms,[-np.inf,*cuts,np.inf],labels=['weak','mid','strong'])
matched=a.strength_bin.notna()
assert len(a)==514 and labels.notna().all()
assert labels[matched].eq(a.loc[matched,'strength_bin']).all()
a['strength_bin']=labels
a=a.rename(columns={'row':'combo','name':'cell','D_floor':'sampling','floor_revised':'control'})
save(a[['cell','combo','err_zero','err_model','cos','optimal','strength_bin','sampling',
        'control','wells','item','scope','source_ms']],'noise')

# Reuse the 514 report groups to check the comparison at the end of section 5.3.
methods=pd.read_csv(D/'models.csv').query("family != 'baseline'")
extra=pd.read_csv(ROOT/'00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/补充模型逐行误差.csv')
folders={f.parent.name: f for f in MODELS.glob('*/*/rows.csv')}
scores=[]
for name in methods.model:
    table=pd.read_csv(folders[name]) if name in folders else extra
    col='err' if name in folders else name
    tab=table.loc[table.proto=='A',['name','row',col]]
    tab=tab.rename(columns={'name':'cell','row':'combo',col:'err'})
    both=a[['cell','combo','strength_bin']].merge(tab,on=['combo','cell'],validate='one_to_one')
    assert len(both)==514
    scores.append(dict(model=name,**both.groupby('strength_bin',observed=True).err.mean().to_dict()))
save(pd.DataFrame(scores)[['model','weak','mid','strong']],'errors_by_strength')

null=[]
for f in sorted(CTRL.glob('null*draws.csv')):
    x=pd.read_csv(f)[['draw','rmse_to_zero']]
    x.insert(0,'cell',f.name[5:-10])
    null.append(x)
save(pd.concat(null),'placebo')
w=pd.read_csv(RESULTS/'stage3_v1w_rows.csv')
save(w.loc[w.v1w,['cell_type','row','blend_v2','zero','zs_level']].rename(columns={'row':'combo'}),'weak24')

# The same anonymous item number identifies a compound in specificity.csv and pairs.csv.
assoc=pd.read_csv(T/'6.1_靶点相对表达与响应特异性/outputs/assoc_table_max.csv')
pairs=pd.read_csv(T/'6.2_作用方式与跨细胞响应模式/out/pairs_all.csv')
order=list(dict.fromkeys(pairs.drug_a.tolist()+pairs.drug_b.tolist()))
idmap={n:i for i,n in enumerate(order)}
assert len(order)==120 and set(order)==set(assoc.sm_name)
assoc['idx']=assoc.sm_name.map(idmap)
assoc['boot_order']=pd.factorize(assoc.sm_name,sort=True)[0]
ann=pd.read_csv(T/'6.1_靶点相对表达与响应特异性/outputs/target_annotation.csv').set_index('sm_name')
e=pd.read_csv(T/'6.1_靶点相对表达与响应特异性/outputs/baseline_wide.csv').set_index('gene')
tnk=['NK cells','T cells CD4+','T cells CD8+','T regulatory cells']
def targets(drug):return [g for g in ann.loc[drug,'matched_symbols'].split(';') if g in e.index]
spread={n:e.loc[targets(n),tnk].T.apply(lambda c:c.max()-c.min()).max() for n in order}
assoc['spread']=assoc.sm_name.map(spread)
save(assoc[['idx','boot_order','cell_type','E','Z','spec','strength','spread']],'specificity')
pairs['a']=pairs.drug_a.map(idmap)
pairs['b']=pairs.drug_b.map(idmap)
assert np.array_equal(pairs[['a','b']].values,np.stack(np.triu_indices(120,1),1))
save(pairs[['a','b','group','cos']],'pairs')
tests=pd.read_csv(T/'6.1_靶点相对表达与响应特异性/outputs/permutation_results.csv')
save(tests.loc[(tests.stat=='rho_spec')&(tests.null=='N1_target_perm'),
               ['stat','null','obs','p_two']],'expression_test')

# Keep the paired identifiers stable across the two target cell types.
tr=pd.read_csv(T/'6.3_共享靶点与预测修正/out/e1_rows.csv').query("model=='blend'").copy()
ref=tr[tr.cell=='B cells'].reset_index(drop=True)
ids=ref.drug.tolist()
mates=ref.partners.tolist()
assert len(ids)==8 and set(ids)==set(mates)
pair_ids=sorted(set(tuple(sorted([ids.index(n),ids.index(m)])) for n,m in zip(ids,mates)))
codes={ids[k]:'ABCD'[i]+str(j+1) for i,pair in enumerate(pair_ids) for j,k in enumerate(pair)}
tr['item']=tr.drug.map(codes)
tr['partner']=tr.partners.map(codes)
tr['same_mode']=[ann.loc[n,'moa']==ann.loc[p,'moa'] for n,p in zip(tr.drug,tr.partners)]
save(tr[['cell','item','partner','same_mode','base','selected_w','corrected','corrected_w03','corrected_w05']].sort_values(['cell','item']),'transfer')
tune=pd.read_csv(T/'6.3_共享靶点与预测修正/out/e2_rows.csv')
grid=[f'w{x/10:.1f}' for x in range(11)]
best=float(tune[grid].mean().idxmin()[1:])
assert len(tune)==53 and tr.selected_w.eq(best).all()
save(tune[['cell']+grid],'weights')
case=[n for n in ids if 'AXL' in targets(n)]
assert len(case)==2 and {codes[n][0] for n in case}=={'C'}
ac=pd.read_csv(T/'6.2_作用方式与跨细胞响应模式/out/anchor_specific_cos.csv').query("analysis=='median' and cell=='Myeloid cells'").copy()
ac['chosen']=ac.drug_a.isin(case)&ac.drug_b.isin(case)
save(ac[['chosen','cos']],'paircheck')
S=e.loc[['AXL'],:].T.reset_index()
S.columns=['cell','log_cpm']
save(S,'case_expression')
print('New tables saved in',D)
