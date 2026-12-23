"""v11 technical audit (verification only, nothing re-tuned): width of the 95% interval of the
DLAC / Global-CP+L2 interval-score ratio under different resampling schemes.
Usage: python v11_boot_check.py wk.npz out.csv
wk.npz holds, per "<data>|<backbone>|<window>|<arm>" with arm M12 (DLAC) or M03 (Global-CP+L2), the stored array
"<arm>|wk" (interval-score sum per test day and unit) of results/fv/<data>_w<window>/<backbone>_0.9.npz."""
import numpy as np, pandas as pd, sys
z=np.load(sys.argv[1]); W=dict(ssen=(0,1,3,4,5),london=(0,1,3,4,5,7),ausgrid=(0,1,2,4,5,7)); B=5000; L=7
from scipy.stats import t as T
rows=[]
def counts(rng,circ):
    st=rng.integers(0,28 if circ else 22,(B,4)); ix=(st[...,None]+np.arange(L)).reshape(B,-1)%28
    C=np.zeros((B,28)); np.add.at(C,(np.repeat(np.arange(B),28),ix.ravel()),1); return C
for g,ws in W.items():
    for bb in ('F01','F03','F05','F06','F07a','F08'):
        a=[z[f'{g}|{bb}|{w}|M12'].astype(float) for w in ws]; b=[z[f'{g}|{bb}|{w}|M03'].astype(float) for w in ws]
        est=sum(x.sum() for x in a)/sum(x.sum() for x in b); r=dict(group=g,bb=bb,est=est)
        for nm,circ,two in (('mbb',0,0),('circular',1,0),('twoway',0,1)):
            rng=np.random.default_rng(20261221); A=D=0
            for x,y in zip(a,b):
                C=counts(rng,circ); X,Y=C@x,C@y
                if two:
                    N=x.shape[1]; U=rng.multinomial(N,np.ones(N)/N,B); X=X*U; Y=Y*U
                A=A+X.sum(1); D=D+Y.sum(1)
            s=A/D; q=np.quantile(s,[.025,.975]); r[nm+'_lo'],r[nm+'_hi']=2*est-q[1],2*est-q[0]; r[nm+'_bias']=s.mean()-est
        wr=np.array([x.sum()/y.sum() for x,y in zip(a,b)]); h=T.ppf(.975,len(wr)-1)*wr.std(ddof=1)/len(wr)**.5
        r.update(win_min=wr.min(),win_max=wr.max(),t_lo=wr.mean()-h,t_hi=wr.mean()+h); rows.append(r)
d=pd.DataFrame(rows); d.to_csv(sys.argv[2],index=False); print(d.round(4).to_string())
