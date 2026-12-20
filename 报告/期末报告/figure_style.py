"""Shared publication style. Coordinates and type sizes are in points at full column width."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.colors import to_rgb

BASE = Path(__file__).resolve().parent
OUT, DATA = BASE/'fig', BASE/'data'
OUT.mkdir(exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
zh = next(n for n in ('STZhongsong','Noto Serif CJK SC','Source Han Serif SC','SimSun','STSong') if n in fonts)
en = 'Times New Roman' if 'Times New Roman' in fonts else 'STIXGeneral'
mpl.rcParams.update({'font.family':[en,zh], 'mathtext.fontset':'stix', 'pdf.fonttype':42,
                     'svg.fonttype':'none','svg.hashsalt':'sl-report','path.simplify':False,
                     'axes.unicode_minus':True,'axes.linewidth':.6})
W=480
ink, slate, gray = '#203746','#465F70','#637784'
teal, rust, blue = '#236F70','#AE553B','#426480'
axis, grid, soft = '#879BA3','#DBE4E6','#EBF3F3'

def shade(color, f):
    return np.array(to_rgb(color))*f + (1-f)

def sheet(height):
    f=plt.figure(figsize=(W/72,height/72),facecolor='white')
    a=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(height,0))
    a.set_axis_off()
    return a

def save(a,name):
    f=a.figure
    f.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None})
    f.savefig(OUT/(name+'.svg'),metadata={'Date':None})
    f.savefig(OUT/(name+'.png'),dpi=360)
    plt.close(f)

def text(a,x,y,s,size=9.6,c=ink,ha='center',strong=False,**kw):
    # All scripts share one Latin / Chinese serif pair; STIX is used for formulae.
    a.text(x,y,s,ha=ha,va='center',color=c,fontsize=size,fontweight='bold' if strong else 'normal',
           zorder=8,**kw)

def line(a,pts,c=axis,lw=.65,z=2,**kw):
    x,y=zip(*pts)
    a.plot(x,y,color=c,lw=lw,solid_capstyle='round',solid_joinstyle='round',zorder=z,**kw)

def rect(a,x,y,w,h,fc,ec='none',lw=.65,z=2):
    a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,zorder=z))

def point(a,x,y,r,c,edge='none',lw=.65,z=5):
    a.add_patch(Circle((x,y),radius=r,facecolor=c,edgecolor=edge,lw=lw,zorder=z))

def arrow(a,*pts,c=slate,lw=.86,head=4.3,dash=False):
    end=np.asarray(pts[-1],float)
    u=end-np.asarray(pts[-2],float)
    u=u/np.linalg.norm(u)
    base=end-head*u
    side=np.array([-u[1],u[0]])*.44*head
    line(a,[*pts[:-1],base+.4*u],c,lw,4,ls=(0,(3,2.2)) if dash else '-')
    a.add_patch(Polygon([end,base+side,base-side],closed=True,fc=c,ec='none',zorder=5))

def heading(a,x,letter,title):
    text(a,x+1,8,letter,13,teal,'left',True)
    text(a,x+16,8,title,10.8,ink,'left')

def plot(a,x,y,w,h):
    H=a.get_ylim()[0]
    ax=a.figure.add_axes([x/W,(H-y-h)/H,w/W,h/H],facecolor='none')
    ax.spines[['right','top']].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color(axis)
    ax.tick_params(axis='both',colors=slate,labelsize=9.3,length=2.4,width=.6,pad=3)
    ax.set_axisbelow(True)
    return ax
