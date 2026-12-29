"""Cozucunun dayanikliligi: kaydin basinda/sonunda dinlenme yoksa, dugmeye basan el gorunurse, isaret yavas/hizli yapilirsa"""
import numpy as np, akis, cozucu, akis_uret as o, esik as r14, sys
from concurrent.futures import ProcessPoolExecutor
def kisa(s,v,t):
    e=np.where(akis.etkin(v,1.1))[0]
    if len(e)<3: return s,v,t
    a,b=max(e[0]-2,0),min(e[-1]+3,len(v)); return s,v[a:b],t[a:b]
def dugme(s,v,t,r):
    v=v.copy()
    for b in (slice(0,6),slice(len(v)-6,len(v))):
        q=v[b]; n=len(q); el=r.normal(0,.6,(1,21,2))+np.stack([np.full((n,21),.3),np.repeat(np.linspace(2.2,1.6,n)[:,None],21,1)],-1); q[:,42:84]=el.reshape(n,42); q[:,99]=1
    return s,v,t
def hiz(s,v,t,c): return s,v,t*c
def hz(a):
    k,S,A=a; r=np.random.default_rng(1); f=dict(asil=lambda *x:x,kisa=kisa,dugme=lambda *x:dugme(*x,r),yavas14=lambda *x:hiz(*x,1.4),hizli07=lambda *x:hiz(*x,.7))[k]; S=[f(*x) for x in S]; return S,cozucu.hazirla(S,A)
if __name__=='__main__':
    A={**cozucu.AYAR,**r14.AY['tepe']}; V=o.akislar('val'); D=o.akislar('val',disi=True)
    is_=[(k,(V if z else D)[c][::4 if z else 3],A) for c in ('normal','akici_bozuk') for k in ('asil','kisa','dugme','yavas14','hizli07') for z in (1,0)]
    with ProcessPoolExecutor(6) as p: H=list(p.map(hz,is_))
    for ad in sys.argv[1:]:
        f=r14.tahminci(ad); R=[cozucu.olc(S,b,f(X),A)[1:] for S,(X,b) in H]; print('==',ad,'(dogru/yanlis/uydurma, puan>=-2.5)')
        for i in range(0,len(is_),2): (d,p),(_,q)=R[i],R[i+1]; g=p>=-2.5; print(f"  {'normal' if i<10 else 'akici_bozuk':12}{is_[i][0]:8} {100*(d&g).mean():5.1f}/{100*(~d&g).mean():4.1f}/{100*(q>=-2.5).mean():4.1f}")
