"""The diagrams show the inference paths; the example string and matrix are schematic."""
from figure_style import sheet, save, text, line, point, arrow, rect, ink, blue, slate, teal, rust, shade

def column(a,x,y,h,parts,total):
    """Concatenation: block height is proportional to input dimension."""
    text(a,x,y-10,'拼接',10.1)
    top=y
    for value,col in parts:
        n=h*value/total
        rect(a,x-12,top,24,n,shade(col,.12),col,.72)
        text(a,x,top+n/2,str(value),10.4,col,strong=True)
        top+=n
    text(a,x,top+11,f'{total} 维',9.8,ink)

def network(a,cx,y,widths,heights):
    """One upright slab per hidden layer; the figures below give the layer widths."""
    positions=[cx+24*(i-(len(widths)-1)/2) for i in range(len(widths))]
    for x,z,h,k in zip(positions,positions[1:],heights,heights[1:]):
        for side in [-1,1]:
            line(a,[(x+5,y+side*h/2),(z-5,y+side*k/2)],shade(blue,.49),.68)
    for x,h,n in zip(positions,heights,widths):
        rect(a,x-5,y-h/2,10,h,shade(blue,.19),blue,.8)
        text(a,x,y+max(heights)/2+11,str(n),9.5,slate)
    text(a,cx,y-max(heights)/2-12,'共享隐藏层' if len(widths)==2 else '全连接隐藏层',10.2)

def output(a,x,y):
    text(a,x,y-25,'基因响应',10.1)
    text(a,x,y,r'$\hat y$',15.0,ink)
    text(a,x,y+24,'18,211 维',9.5,slate)

def smiles():
    a=sheet(139)
    # A window spans five adjacent symbols. Only the upper path uses SMILES.
    text(a,39,9,'SMILES 字符串',10.35)
    rect(a,11,20,49,17,shade(rust,.065),rust,.85)
    for i,char in enumerate('CC(=O)NC'):
        text(a,6+i*9.9,28,char,10.6,ink,strong=False)
    arrow(a,(82,28),(95,28))
    text(a,120,21,'字符嵌入',10.2)
    text(a,120,35,'16 维',9.6,slate)
    arrow(a,(146,28),(161,28))
    text(a,193,21,'一维卷积',10.2)
    text(a,193,35,'全局最大池化',9.0,slate)
    arrow(a,(224,28),(239,28),c=teal)
    for y,title,embedding in [(59,'药物编号','药物嵌入'),(101,'细胞类型编号','细胞嵌入')]:
        text(a,39,y,title,10.15)
        arrow(a,(81,y),(124,y))
        text(a,159,y,embedding,10.15,blue)
        arrow(a,(192,y),(239,y),c=blue)
    column(a,254,18,104,[(64,teal),(128,blue),(128,blue)],320)
    arrow(a,(270,70),(284,70))
    network(a,316,70,[256,512,1024],[21,35,56])
    arrow(a,(350,70),(371,70))
    text(a,382,45,'低维坐标',10.1)
    text(a,382,70,r'$\hat z$',15,teal)
    text(a,382,94,'25 维',9.5,slate)
    arrow(a,(393,70),(442,70))
    text(a,417,61,'SVD',9.5,slate)
    text(a,417,79,'还原',9.4,slate)
    output(a,455,70)
    save(a,'smiles_cnn')

def mag_mlp():
    a=sheet(116)
    # The two means leave the queried combination out.
    text(a,45,8,'药物',9.8)
    for i,char in enumerate('细胞类型'):
        text(a,6,26+10.4*i,char,9.35)
    for i in range(6):
        for j in range(7):
            x,y=16+8.5*j,17+8.5*i
            col=shade(blue,.125)
            if i==1: col=shade(blue,.84)
            if j==2: col=shade(teal,.83)
            if i==1 and j==2:
                rect(a,x,y,7.6,7.6,'white',ink,.8)
                text(a,x+3.8,y+3.8,'?',8.35,ink,strong=True)
            else: rect(a,x,y,7.6,7.6,col)
    text(a,43,91,'? 为待测组合',9.1,slate)
    arrow(a,(77,29.3),(91,29.3),c=blue)
    arrow(a,(36.8,69),(36.8,76.5),(91,76.5),c=teal)
    for y,name,sym,col in [(29.3,'同一细胞类型',r'$x_c$',blue),(76.5,'同一药物',r'$x_j$',teal)]:
        text(a,124,y-7,name,9.75,ink)
        text(a,116,y+7,'均值',9.6,col)
        text(a,134,y+7,sym,12.2,col)
        arrow(a,(155,y),(172,y),c=col)
    column(a,187,17,71,[(32,blue),(32,teal)],64)
    arrow(a,(202,52.5),(215,52.5))
    network(a,235,52.5,[512,512],[34,34])
    line(a,[(254,52.5),(263,52.5)],slate,.86)
    point(a,263,52.5,1.4,slate)
    arrow(a,(263,52.5),(263,27),(275,27))
    arrow(a,(263,52.5),(263,78),(275,78))
    # Two heads share hidden layers. The lower one also uses the norm of x_j.
    for y,title,formula in [(27,'方向分支',r'$u,\ \|u\|_2=1$'),(78,'幅度分支',r'$m>0$')]:
        rect(a,278,y-16,58,32,shade(teal,.074),teal,.75)
        text(a,307,y-6,title,10.3,teal)
        text(a,307,y+6.8,formula,10.6,ink)
    point(a,164,76.5,1.3,teal)
    arrow(a,(164,76.5),(164,108),(307,108),(307,95.5),c=teal,lw=.8,dash=True)
    rect(a,198,101,76,13,'white',z=6)
    text(a,225,107.6,'响应强度',9.25,teal)
    text(a,257,107.6,r'$\|x_j\|_2$',10.8,teal)
    arrow(a,(338,27),(355,27),(355,43))
    arrow(a,(338,78),(355,78),(355,62))
    point(a,355,52.5,7.6,'white',ink,.92)
    text(a,355,52.1,r'$\times$',13,ink)
    arrow(a,(364.5,52.5),(376,52.5))
    text(a,390,27.5,'预测坐标',9.8)
    text(a,390,52.5,r'$m u$',13.2,teal)
    text(a,390,76.5,'32 维',9.4,slate)
    arrow(a,(405,52.5),(443,52.5))
    text(a,424,43,'取中位数',8.9,slate)
    text(a,424,62,'再还原',8.9,slate)
    output(a,456,52.5)
    save(a,'mag_mlp')

if __name__=='__main__':
    smiles()
    mag_mlp()
