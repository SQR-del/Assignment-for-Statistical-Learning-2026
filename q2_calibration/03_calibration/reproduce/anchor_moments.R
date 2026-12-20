# Estimate full-fit standard errors using only visible wells. Run inside a separate output directory.
suppressMessages({library(limma);library(edgeR);library(parallel)})
root=Sys.getenv("QROOT");cache=file.path(root,"cache_official")
genes=readLines(file.path(cache,"genes_de_train_order.txt"))
ix=match(genes,readLines(file.path(cache,"genes.txt")))
ctlist=c("NK_cells","T_cells_CD4_","T_cells_CD8_","T_regulatory_cells","B_cells","Myeloid_cells")
tag=function(x) gsub("[^[:alnum:]]","_",x)
pc=c("Belinostat","Dabrafenib");dc="Dimethyl Sulfoxide"
dir.create("features",showWarnings=FALSE)
load_panel=function(ct,r){
    path=if(ct %in% ctlist[5:6]) file.path(root,"official_fit",ct) else file.path(root,"sim",ct,sprintf("small_r%02d",r))
    names=read.csv(file.path(path,"compounds.csv"))$sm_name
    all=read.csv(file.path(cache,paste0(ct,"_samples.csv")))
    keep=which(all$sm_name %in% c(dc,names))
    S=all[keep,]
    conn=file(file.path(cache,paste0(ct,".i32")),"rb")
    on.exit(close(conn))
    M=vapply(keep,function(j){
        seek(conn,where=4*(j-1)*length(genes),origin="start")
        readBin(conn,"integer",n=length(genes),size=4)
    },integer(length(genes)))
    colnames(M)=S$sample;rownames(M)=seq_len(nrow(M))
    sm=relevel(factor(tag(S$sm_name)),ref=tag(dc))
    X=model.matrix(~ 0+sm+factor(S$donor_id)+factor(S$plate_name)+factor(S$row))
    colnames(X)=make.names(colnames(X))
    q=qr(X);X=X[,sort(q$pivot[seq_len(q$rank)]),drop=FALSE]
    C=makeContrasts(contrasts=paste0("sm",tag(names)," - sm",tag(dc)),levels=X)
    # No target full fit, total counts, labels, degrees of freedom or effect estimates are read.
    norm=calcNormFactors(DGEList(M))
    lib=norm$samples$lib.size*norm$samples$norm.factors
    E=t(log2(t(M+0.5)/(lib+1)*1e6))
    F=lmFit(E,X)
    fit0=F$coefficients%*%t(X)
    rss0=(E-fit0)^2
    logs=log2(M+0.5)
    x=rowMeans(logs)
    coord=t(t(fit0)+log2(lib+1)-log2(1e6))
    zero=rowSums(M)==0
    lever=1-rowSums(qr.Q(qr(X))^2)
    ord=!(S$sm_name %in% c(dc,pc));ref=S$sm_name==dc
    d=nrow(S)-ncol(X); k=2*129
    expected=x
    scal=read.csv(file.path(path,'scalars.csv'))
    stopifnot(d==scal$df_resid,nrow(S)==scal$n_samples,!anyNA(ix))
    # Forecast 129 further ordinary combinations, three measurements and one parameter each.
    # Partial pooling toward the visible control group is a second, prespecified scenario.
    proj=function(method){
      nochange=(method=='replay')
      use=switch(method,control=ref,mix=ord|ref,ordinary=ord,replay=ord)
      extra=if(nochange)0 else k
      msq=function(R){
        base=rowSums(R)
        missing=rowSums(R[,use,drop=FALSE])/sum(lever[use])
        (base+extra*missing)/(d+extra)
      }
      sx=(rowSums(logs)+1.5*extra*rowMeans(logs[,use,drop=FALSE]))/(nrow(S)+1.5*extra)
      sy=msq(rss0)^0.25
      line=lowess(sx[!zero],sy[!zero],f=.5)
      g=approxfun(line,rule=2,ties=list("ordered",mean))
      W=matrix(1/g(coord)^4,nrow=nrow(E))
      H=lmFit(E,X,weights=W)
      cf=contrasts.fit(H,C)
      raw=(E-H$coefficients%*%t(X))^2*W
      s2=msq(raw)
      # Retain the effective sample size of the *available* observations in variance shrinkage.
      shrink=squeezeVar(s2,df=d)
      ss=sqrt(shrink$var.post)
      se=cf$stdev.unscaled*ss
      if(nochange){
        su0=readBin(file.path(path,"su.f32"),"double",n=length(se),size=4)
        var0=readBin(file.path(path,"s2post.f32"),"double",n=length(ss),size=4)
        gap=max(abs(log(as.numeric(se[ix,])/(su0*sqrt(var0)))))
        cat("replay",ct,r,"max log error",gap,"\n");stopifnot(gap<0.001)
      }
      dst=file.path('features',sprintf('%s_r%02d_%s',ct,r,method))
      writeBin(as.numeric(se[ix,]),paste0(dst,'.f32'),size=4)
      prior=if(is.finite(shrink$df.prior))min(shrink$df.prior,1000) else scal$df_prior
      data.frame(ct=ct,rep=r,method=method,d=d,dplus=d+extra,d0=shrink$df.prior,nu=d+extra+prior,lo=min(se),hi=max(se),lmean=mean(log(se)))
    }
    m=if(r==0)c('replay','ordinary','mix','control') else c('ordinary','mix','control')
    m=m[!file.exists(file.path("features",sprintf('%s_r%02d_%s.f32',ct,r,m)))]
    do.call(rbind,lapply(m,proj))
}
args=commandArgs(TRUE)
jobs=expand.grid(ct=ctlist,rep=0:30,stringsAsFactors=FALSE)
jobs=subset(jobs,rep==0 | ct %in% ctlist[1:4])
if('smoke'%in%args)jobs=jobs[c(1,3),]
if('fixed'%in%args)jobs=subset(jobs,rep==0)
go=function(i){
    ct=jobs$ct[i];r=jobs$rep[i]
    dst=file.path('features',sprintf('%s_r%02d.csv',ct,r))
    exist=if(file.exists(dst))read.csv(dst) else NULL
    if('control'%in%exist$method)return(exist)
    q=rbind(exist,load_panel(ct,r))
    write.csv(q,dst,row.names=FALSE)
    if(r==0 || i%%8==0)cat(i,ct,r,round(q$nu,1),format(Sys.time(),'%T'),'\n')
    q
}
st=proc.time()
ans=mclapply(seq_len(nrow(jobs)),go,mc.cores=as.integer(Sys.getenv('NWORK','6')),mc.preschedule=FALSE)
if(any(vapply(ans,inherits,logical(1),'try-error'))){print(head(Filter(function(x)inherits(x,'try-error'),ans),1));stop('panel failed')}
if(!any(c('smoke','fixed')%in%args))write.csv(do.call(rbind,ans),'features/panels.csv',row.names=FALSE)
print(proc.time()-st)
