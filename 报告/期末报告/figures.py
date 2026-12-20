"""Recreate the report's four statistical figures from the supplied aggregate tables."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from matplotlib.ticker import NullLocator
from figure_style import (DATA, sheet, save, plot, heading, text, line, point, rect,
                          ink, slate, gray, blue, teal, rust, axis, grid, shade)

def read(name):
    return pd.read_csv(DATA/(name+'.csv'))

def labels():
    # Preserve the original 200 equal-width bins and counts, including isolated tail bins.
    d=json.loads((DATA/'label_histogram.json').read_text(encoding='utf8'))
    assert d['total']==602*18211==d['pos']+d['neg']
    a=sheet(146)
    for x,key,title in [(0,'absolute','标签绝对值'), (249,'signed','带符号的标签')]:
        heading(a,x,'a' if x==0 else 'b',title)
        row=d[key]
        counts=np.asarray(row['counts'])
        assert len(counts)==200 and counts.sum()==d['total']
        bins=np.linspace(row['minimum'],row['maximum'],201)
        ax=plot(a,x+39,23,186,90)
        ax.set_yscale('log')
        ax.set_ylim(.5,1.35e7)
        ax.set_yticks([1,100,10000,1000000],['1',r'$10^2$',r'$10^4$',r'$10^6$'])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y',color=grid,lw=.55)
        ax.set_ylabel('标签数',color=slate,fontsize=9.6,labelpad=3)
        c=teal if not x else blue
        # A count of zero has no height on the log axis, and is never shown as one.
        y=np.maximum(counts,.5)
        ax.stairs(y,bins,baseline=.5,fill=True,color=shade(c,.16),lw=0)
        ax.stairs(np.where(counts>0,counts,np.nan),bins,baseline=.5,color=c,lw=.8)
        if not x:
            ax.set_xlim(-.6,161)
            ax.set_xticks([0,40,80,120,160])
            ax.set_xlabel(r'$|y_g|$',fontsize=11.5,labelpad=0,color=ink)
            pct=100*d['below_one']/d['total']
            text(a,130,46,f'绝对值小于 1 的占 {pct:.1f}%',9.8,teal)
        else:
            ax.set_xlim(-136,165)
            ax.set_xticks([-120,-60,0,60,120])
            ax.set_xlabel(r'$y_g$',fontsize=11.5,labelpad=0,color=ink)
            for px,k,lab in [(329,'neg','负值'),(434,'pos','正值')]:
                text(a,px,46,f"{lab}占 {100*d[k]/d['total']:.1f}%",9.8,blue)
    save(a,'labels')

def patterns():
    a=sheet(156)
    heading(a,0,'a','602 个组合的整体响应幅度')
    heading(a,249,'b','同药跨细胞的平均相关系数')
    y=np.sort(read('eda').rms.to_numpy())[::-1]
    assert len(y)==602
    share=np.sum(y[:30]**2)/np.sum(y**2)
    ax=plot(a,32,25,195,101)
    ax.set_yscale('log')
    ax.set_xlim(0,606)
    ax.set_ylim(.40,17)
    ax.set_xticks([1,150,300,450,602])
    ax.set_yticks([.5,1,2,5,10],['0.5','1','2','5','10'])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y',color=grid,lw=.52)
    ax.set_ylabel('整体响应幅度',fontsize=9.4,color=slate,labelpad=3)
    text(a,130,150,'组合排名',9.5,slate)
    ax.axvspan(.8,30.5,facecolor=shade(rust,.10),zorder=0)
    ax.plot(np.arange(30,603),y[29:],color=blue,lw=1.4)
    ax.plot(np.arange(1,31),y[:30],color=rust,lw=1.75)
    ax.plot([30],[y[29]],'o',color=rust,ms=4.4,mec='white',mew=.7)
    ax.plot([30,66,97],[y[29],7.05,7.05],lw=.74,color=rust)
    ax.text(104,7.05,'前 30 个组合',color=rust,va='center',fontsize=9.8)
    ax.text(104,3.52,f'占标签平方和的 {share:.1%}',color=ink,va='center',fontsize=9.4)
    mid=np.median(y)
    ax.plot([301,301,330],[mid,1.39,1.39],color=slate,lw=.64)
    ax.plot([301],[mid],'o',color=blue,ms=4.1,mec='white',mew=.55)
    ax.text(343,1.39,f'中位数 {mid:.3f}',color=ink,va='center',fontsize=9.3)
    r=read('corr').set_index('Unnamed: 0')
    names={'T cells CD4+':'CD4','T regulatory cells':'Treg','T cells CD8+':'CD8','NK cells':'NK'}
    pairs=sorted([(r.loc[i,j],names[i],names[j]) for i,j in combinations(r.columns,2)],reverse=True)
    x0,x1=323,445
    for v in [0,.1,.2]:
        x=x0+(x1-x0)*v/.25
        line(a,[(x,24),(x,126)],grid,.66)
        text(a,x,136,'0' if not v else f'{v:.1f}',9.4,slate)
    for i,(v,u,w) in enumerate(pairs):
        py=33+i*17
        px=x0+v/.25*(x1-x0)
        col=teal if i==0 else blue
        text(a,315,py,u+' – '+w,9.9,ink,'right')
        line(a,[(x0,py),(px,py)],shade(col,.61),1.4)
        point(a,px,py,3.25,col,'white',.62)
        text(a,474,py,f'{v:.2f}',10.3,col if not i else ink,'right',i==0)
    line(a,[(x0,126),(x1,126)],axis)
    text(a,(x0+x1)/2,150,'Pearson 相关系数',9.5,slate)
    save(a,'patterns')

def rankings():
    m=read('models')
    m=m[m.family!='baseline'].sort_values('objective')
    assert len(m)==21
    r=m[['objective','private']].rank(method='average')
    a=sheet(139)
    heading(a,0,'a','内部排名与私有榜排名')
    heading(a,249,'b','各项指标与两榜的秩相关')
    ax=plot(a,31,23,185,86)
    ax.set_xlim(.1,21.9)
    ax.set_ylim(-.2,22.2)
    ax.set_xticks([1,5,10,15,21])
    ax.set_yticks([1,5,10,15,21])
    ax.grid(axis='y',color=grid,lw=.48)
    ax.set_ylabel('私有榜排名',fontsize=9.5,color=slate,labelpad=2)
    text(a,124,131,'内部综合排名',9.6,slate)
    ax.plot([1,21],[1,21],ls=(0,(3,2.5)),lw=.86,color=axis)
    # One x-position per model. Ties in the private score use their average rank.
    for x,y in r.to_numpy():
        col=rust if abs(x-y)>=5 else teal
        ax.scatter(x,y,s=31,facecolor=col,edgecolors='white',linewidths=.65,zorder=3)
    for name,txt,loc,align in [('14_Mag-MLP加类比编码','Mag-MLP 加类比编码',(11.9,2.55),'left'),
                              ('11_普通MLP','普通 MLP',(4.9,16.7),'center')]:
        x,y=r.loc[m.model==name].to_numpy()[0]
        ax.annotate(txt,(x,y),loc,color=rust,ha=align,va='center',fontsize=9.2,
                    bbox=dict(facecolor='white',edgecolor='none',pad=.6),
                    arrowprops={'arrowstyle':'-','lw':.7,'color':rust,'shrinkA':2,'shrinkB':3.6})
    # Use a common scale for both leaderboards and the same S-selected subset.
    fields=[('A','协议 A'),('Vall','V 全部'),('Vweak','V 弱锚点'),('objective','综合 S')]
    for i,(_,label) in enumerate(fields):
        text(a,296,62+i*20,label,9.8,ink,'right')
    for left,board,caption in [(303,'private','私有榜'),(394,'public','公开榜')]:
        text(a,left+41,26,caption,10.1,ink)
        line(a,[(left,34),(left+82,34)],axis,.68)
        for k,(d,group) in enumerate([(m,'全部 21'),(m.head(15),'前 15')]):
            x=left+20+42*k
            text(a,x,43,group,9.4,slate)
            rho=[spearmanr(d[field],d[board]).statistic for field,_ in fields]
            for i,value in enumerate(rho):
                y=62+i*20
                rect(a,x-20,y-9.3,40,18.6,shade(teal,.035+.36*value**2))
                text(a,x,y,f'{value:.2f}',10.8,ink,'center',value==max(rho))
    save(a,'rank')

def calibration():
    a=sheet(163)
    df=read('calibration')
    assert len(df)==4*58
    for i,(key,title,limit) in enumerate([('abs_pp','组合幅度变化率 MAE（百分点）',25),
                                          ('gene_mae','逐基因幅度 MAE',.25)]):
        left=249*i
        heading(a,left,'ab'[i],title)
        means=df.groupby(['cell','method'])[key].mean().unstack()
        x0,x1=left+36,left+185
        text(a,left+212,22,'降幅',9.6,slate)
        for f in np.linspace(0,1,6):
            x=x0+f*(x1-x0)
            line(a,[(x,24),(x,123)],grid,.55)
            tick='0' if f==0 else (f'{f*limit:.0f}' if not i else f'{f*limit:.2f}')
            text(a,x,133,tick,9.2,slate)
        for k,cell in enumerate(['NK','CD4','CD8','Treg']):
            y=38+k*24
            pre,post=means.loc[cell,['不校准','两者都调']]
            text(a,x0-7,y,cell,10,ink,'right')
            for value,dy,color in [(pre,-6.1,'#B7C6CC'),(post,.9,teal)]:
                rect(a,x0,y+dy,(x1-x0)*value/limit,5.2,color)
            text(a,left+212,y,f'{1-post/pre:.1%}',10.1,teal if cell=='CD8' else ink,strong=cell=='CD8')
        line(a,[(x0,123),(x1,123)],axis)
    for x,color,lab in [(150,'#B7C6CC','不校准'),(222,teal,'同时校准自由度与标准误')]:
        rect(a,x,149.5,13,5.5,color)
        text(a,x+19,152.5,lab,9.5,ink,'left')
    save(a,'calibrate')

if __name__=='__main__':
    labels()
    patterns()
    rankings()
    calibration()
