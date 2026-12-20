"""Figures 7–10. The two pairs of panels share the first six figures' typesetting."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from matplotlib.ticker import NullLocator
from figure_style import (DATA, heading, sheet, save, plot, text, rect, point, line,
                          ink, slate, teal, blue, axis, grid, shade, rust)


def read(name):
    return pd.read_csv(DATA/(name+'.csv'))


def interval(a, x, y, data, color, width=8):
    """The range from the 10th to 90th percentile, the central half, and the mean."""
    q10,q25,q75,q90=np.quantile(data,[.10,.25,.75,.90])
    line(a,[(x(q10),y),(x(q90),y)],color,.88)
    for z in [q10,q90]:
        line(a,[(x(z),y-2.5),(x(z),y+2.5)],color,.77)
    rect(a,x(q25),y-width/2,x(q75)-x(q25),width,shade(color,.24),color,.55)
    point(a,x(np.mean(data)),y,3.12,color,'white',.66)


def noise_reference():
    a=sheet(157)
    heading(a,0,'a','对照孔重分组')
    heading(a,249,'b','孔内重抽样')
    p=read('placebo')
    n=read('noise').query("scope=='eligible'")
    names=['NK','CD4','CD8','Treg','B 细胞','髓系细胞']
    pkeys=['NK_cells','T_cells_CD4_','T_cells_CD8_','T_regulatory_cells','B_cells','Myeloid_cells']
    nkeys=['NK cells','T cells CD4+','T cells CD8+','T regulatory cells']
    for left,data,keys,field,col in [(0,p,pkeys,'rmse_to_zero',blue),(249,n,nkeys,'sampling',teal)]:
        x0,x1=left+48,left+192
        def x(v):return x0+(v-.32)/.46*(x1-x0)
        for v in [.35,.45,.55,.65,.75]:
            px=x(v)
            line(a,[(px,28),(px,130)],grid,.56)
            text(a,px,140,f'{v:.2f}',9.0,slate)
        text(a,left+213,20,'均值',9,slate)
        line(a,[(x0,130),(x1,130)],axis)
        for i,key in enumerate(keys):
            vals=data.loc[data.cell==key,field].to_numpy()
            y=34+i*17.7 if not left else 39+i*26
            text(a,x0-7,y,names[i],9.8,ink,'right')
            interval(a,x,y,vals,col)
            text(a,left+213,y,f'{vals.mean():.3f}',9.7,col)
        text(a,(x0+x1)/2,152,'整体响应幅度' if not left else '孔内抽样误差',9.3,slate)
    save(a,'noise_reference')


def gains():
    n=read('noise')
    strong=n.strength_bin=='strong'
    g=n.err_zero-n.err_model
    a=sheet(166)
    heading(a,0,'a','各组合的预测误差')
    heading(a,249,'b','强响应组的贡献')
    ax=plot(a,34,24,184,109)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ticks=[.5,1,2,5,10]
    for side in (ax.xaxis,ax.yaxis):
        side.set_ticks(ticks,labels=[str(v) for v in ticks])
        side.set_minor_locator(NullLocator())
    ax.set_xlim(.4,14)
    ax.set_ylim(.4,14)
    ax.grid(axis='both',color=grid,lw=.45)
    ax.plot([.4,14],[.4,14],color=slate,ls=(0,(3,2.4)),lw=.78,zorder=2)
    groups=[('weak','弱响应组',blue,.45,10),('mid','中等响应组',teal,.56,11),
            ('strong','强响应组',rust,.76,13)]
    for index,(key,label,color,alpha,size) in enumerate(groups):
        rows=n[n.strength_bin==key]
        ax.scatter(rows.err_zero,rows.err_model,facecolor=color,s=size,alpha=alpha,
                   edgecolors='none',zorder=3)
        py=.92-.12*index
        ax.plot([.055],[py],transform=ax.transAxes,ls='none',marker='o',ms=4.8,
                mec='white',mew=.55,mfc=color,zorder=6)
        ax.text(.098,py,label,transform=ax.transAxes,va='center',ha='left',fontsize=9.0,
                color=ink,zorder=6)
    ax.set_ylabel('融合模型预测误差',fontsize=9.6,color=slate,labelpad=3)
    text(a,126,158,'全零预测误差',9.6,slate)
    for py,lab,num,den,detail in [
            (45,'组合数占比',int(strong.sum()),len(n),f'{strong.sum()} / {len(n)}'),
            (99,'误差净降幅占比',g[strong].sum(),g.sum(),f'{g[strong].sum():.2f} / {g.sum():.2f}')]:
        frac=num/den
        text(a,252,py-11,lab,10,ink,'left')
        text(a,473,py-11,detail,10,slate,'right')
        rect(a,252,py+1,179,10,shade(blue,.14))
        rect(a,252,py+1,179*frac,10,rust)
        text(a,474,py+6,f'{frac:.1%}',11.4,rust,'right',True)
    for percent in [0,25,50,75,100]:
        px=252+1.79*percent
        line(a,[(px,129),(px,133)],axis)
        text(a,px,141,str(percent),9.2,slate)
    line(a,[(252,130),(431,130)],axis)
    text(a,341.5,158,'占比（%）',9.4,slate)
    save(a,'model_gains')


def specificity():
    q=read('specificity')
    p=read('pairs')
    a=sheet(169)
    heading(a,0,'a','靶点相对表达与响应特异性')
    heading(a,249,'b','药物配对与跨细胞响应模式的相似性')
    ax=plot(a,33,25,187,111)
    ax.set_yscale('log')
    ax.set_yticks([.5,1,2,4,8],labels=['0.5','1','2','4','8'])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-1.88,1.88)
    ax.set_ylim(.38,10)
    ax.set_xticks([-1.5,-.75,0,.75,1.5],labels=['−1.5','−0.75','0','0.75','1.5'])
    ax.grid(axis='y',color=grid,lw=.55)
    ax.scatter(q.Z,q.spec,s=10,facecolor=teal,edgecolor='none',alpha=.45)
    ax.axvline(0,color=axis,ls=(0,(2,2.5)),lw=.68,zorder=0)
    ax.set_ylabel('响应特异性 H',fontsize=9.5,color=slate,labelpad=3)
    text(a,218,8,f'ρ = {spearmanr(q.Z,q.spec).statistic:.3f}',9.6,teal,'right')
    text(a,127,162,'靶点相对表达 Z',9.6,slate)
    x0,x1=365,445
    def x(y):return x0+(y+.25)/1.1*(x1-x0)
    for v in [-.2,0,.4,.8]:
        xx=x(v)
        line(a,[(xx,33),(xx,136)],axis if v==0 else grid,.72 if v==0 else .47)
        text(a,xx,146,f'{v:g}'.replace('-','−'),8.9,slate)
    line(a,[(x0,136),(x1,136)],axis)
    for xx,h in [(262,'共享靶点'),(304,'作用方式'),(342,'配对数'),(405,'余弦相似度'),(464,'均值')]:
        text(a,xx,24,h,9.0,slate)
    cats=[('same_moa','是','相同',teal),('shared_target','是','不同',blue),
          ('unrelated','否','不同',blue)]
    for i,(group,shared,mode,col) in enumerate(cats):
        vals=p.loc[p.group==group,'cos'].to_numpy()
        y=50+i*34
        text(a,262,y,shared,9.8,ink)
        text(a,304,y,mode,9.8,ink)
        text(a,342,y,f'{len(vals):,}',9.6,ink)
        interval(a,x,y,vals,col,10)
        text(a,464,y,f'{vals.mean():.3f}',10.0,col,'center',not i)
    save(a,'specificity')


def transfer():
    t=read('transfer')
    assert t.selected_w.eq(0.2).all()
    a=sheet(190)
    for left,letter,ct,lab in [(0,'a','B cells','B 细胞'),(249,'b','Myeloid cells','髓系细胞')]:
        heading(a,left,letter,lab)
        df=t[t.cell==ct].sort_values('item')
        def x(z):return left+108+z*79
        for q in [-1,-.5,0,.5,1]:
            line(a,[(x(q),24),(x(q),161)],axis if q==0 else grid,.86 if q==0 else .48)
            text(a,x(q),170,f'{q:g}'.replace('-','−'),8.9,slate)
        text(a,left+211,16,'误差降幅',8.9,slate)
        for i,r in enumerate(df.itertuples()):
            y=31+i*16.8+(i//2)*2.3
            v=r.base-r.corrected
            col=teal if v>0 else rust
            text(a,left+15,y,r.item,9.5,ink,'right')
            rect(a,min(x(0),x(v)),y-3.4,abs(x(v)-x(0)),6.8,shade(col,.75))
            value=f'{v:+.3f}' if abs(v)>=.0005 else f'{v:+.4f}'
            text(a,left+228,y,value.replace('-','−'),9.6,col,'right',abs(v)>.8)
        line(a,[(x(-1),161),(x(1),161)],axis)
        text(a,left+108,184,'原误差减修正后误差',9.3,slate)
    save(a,'transfer')

if __name__=='__main__':
    noise_reference()
    gains()
    specificity()
    transfer()
