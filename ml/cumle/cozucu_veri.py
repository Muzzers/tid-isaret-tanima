"""Cozucunun kendi urettigi parcalar, gercek isaret sinirlarina gore etiketli: tek isareti kapsiyorsa kelime, degilse 226. Kare hizi yuksek tutulur; seyreltmeyi egitim artirmasi yapar."""
import numpy as np, akis, cozucu, esik as r14, dayaniklilik as k21
from concurrent.futures import ProcessPoolExecutor
RED=226
def is_(a):
    kume,no,n=a; d=akis.Veri(kume); r=np.random.default_rng([11,no,len(kume)]); X,Y=[],[]; ks=sorted(set(d.kisi)); ix={k:np.where(d.kisi==k)[0] for k in ks}
    A={**cozucu.AYAR,**r14.AY['tepe'],'pay':7}; KO=[((0,.3),False,False),((.3,1.),False,False),((.12,.5),False,True),((.12,.5),False,True)]
    while len(X)<n:
        c=r.choice(ix[r.choice(ks)],r.choice([1,2,3,4],p=[.1,.35,.35,.2])); du,b,ak=KO[r.integers(4)]
        v,t=akis.akis([d.klip(i) for i in c],r,du,(18.,30.),b,ak); g=akis.SINIR
        u=r.random()
        if u<.3: _,v,t=k21.kisa(0,v,t)
        elif u<.45: _,v,t=k21.dugme(0,v,t,r)
        for _,_,a,b_,_ in cozucu.parcalar(v,t,A)[1]:
            p,q=t[a],t[b_-1]; ort=[max(0,min(q,e)-max(p,s))/max(e-s,.1) for s,e in g]; w=int(np.argmax(ort)); diger=max([o for i,o in enumerate(ort) if i!=w],default=0)
            tas=(q-p)-(g[w][1]-g[w][0])
            if ort[w]>=.8 and diger<=.2: y=int(d.y[c[w]])
            elif diger>=.4 or ort[w]<=.5: y=RED
            else: continue
            if y==RED and r.random()<.35: continue
            if b_-a>=8: X.append(v[a:b_].astype(np.float16)); Y.append(y)
    return X[:n],Y[:n]
if __name__=="__main__":
    for kume,n in (("train",7000),("val",1100)):
        with ProcessPoolExecutor(6) as p: o=list(p.map(is_,[(kume,j,n) for j in range(6)]))
        X=sum((a for a,_ in o),[]); Y=np.array(sum((b for _,b in o),[]))
        np.savez(akis.K/f"data/onbellek/akis2_{kume}.npz",x=np.concatenate(X),boy=np.array([len(x) for x in X]),y=Y); print(kume,len(Y),"olumsuz",(Y==RED).sum(),"kare",sum(map(len,X)))
