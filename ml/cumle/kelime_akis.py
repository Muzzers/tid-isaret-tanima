"""Surekli KELIME modu: eski kural (.6 / .4 sn) ile kalipsiz cozucu. Olcut: isaret dizisi tam dogru mu, fazladan/eksik kelime var mi?"""
import numpy as np, akis, cozucu, akis_uret as o, esik as r14, sys
from concurrent.futures import ProcessPoolExecutor
def hz(a):
    S,A=a; X=[];B=[]
    for s,v,t in S:
        n,P,bos=cozucu.parcalar(v,t,A); B.append((n,P,bos,len(X))); X+=[akis.girdi(v[x:y]) for _,_,x,y,_ in P]
    return np.stack(X),B
def yol(n,P,bos,L,A):
    B=[(0.,[])]
    for j in range(1,n+1):
        c=[(B[j-1][0]-A['atla']*bos[j-1],B[j-1][1])]
        for q,(i,jj,_,_,s) in enumerate(P):
            if jj==j: c.append((B[i][0]+L[q].max()-A['w']*.5*((np.log(s)-A['mu'])/A['sd'])**2,B[i][1]+[int(L[q].argmax())]))
        B.append(max(c,key=lambda z:z[0]))
    return B[n][1]
def wer(a,b):
    d=np.arange(len(b)+1)
    for i,x in enumerate(a):
        e=[i+1]
        for j,y in enumerate(b): e.append(min(e[-1]+1,d[j+1]+1,d[j]+(x!=y)))
        d=e
    return d[-1]
if __name__=='__main__':
    D=o.akislar('val',disi=True); A0={**cozucu.AYAR,**r14.AY['tepe']}
    with ProcessPoolExecutor(5) as p: H=list(p.map(hz,[(D[k],A0) for k in D]))
    for ad in sys.argv[1:]:
        f=r14.tahminci(ad); s={}
        for k,(X,B) in zip(D,H):
            P=f(X); r={}
            for atla in (2.,8.):
                h=[yol(n,pr,bos,np.log(P[b:b+len(pr)]+1e-4),{**A0,'atla':atla}) for n,pr,bos,b in B]; r[f'cozucu{atla:.0f}']=h
            for g,kr in (('eski',{}),('b.4',dict(bosluk=.4,enaz=8))):
                S=[[akis.girdi(v[a:b]) for a,b in akis.ayir(v,t,**kr)] for _,v,t in D[k]]; Q=f(np.stack(sum(S,[]))); c=0; h=[]
                for z in S: h.append([int(x) for x in Q[c:c+len(z)].argmax(1)]); c+=len(z)
                r[g]=h
            s[k]={g:(100*np.mean([list(x[0])==y for x,y in zip(D[k],h)]),100*sum(wer(x[0],y) for x,y in zip(D[k],h))/sum(len(x[0]) for x in D[k])) for g,h in r.items()}
        print('==',ad,'(dizi tam dogru / kelime hata orani)'); [print(f"  {g:8}",' | '.join(f"{k} {s[k][g][0]:5.1f}/{s[k][g][1]:5.1f}" for k in s)) for g in ('eski','b.4','cozucu2','cozucu8')]
