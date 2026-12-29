"""Cozucu: kabul esigi. Dogru cumle / yanlis cumle (kalip akislari) ve kalip disi akislarda uydurma orani."""
import numpy as np, akis_uret as o, cozucu, akis, sys, time
def serbest(n,pr,bos,L,A):  # kalip zorlamasi olmadan en iyi yol, isaret basina
    b={0:(0.,0)}; G={}
    for q,(i,j,x,y,s) in enumerate(pr): G.setdefault(j,[]).append((i,L[q].max()-A['w']*.5*((np.log(s)-A['mu'])/A['sd'])**2))
    B=[(0.,0)]+[None]*n
    for j in range(1,n+1):
        c=[(B[j-1][0]-A['atla']*bos[j-1],B[j-1][1])]+[(B[i][0]+l,B[i][1]+1) for i,l in G.get(j,[])]; B[j]=max(c)
    return B[n]
AY=dict(temel=dict(atla=8.,seviye=(.1,.2,.35,.5,.7)),tepe=dict(atla=8.,w=.25,seviye=(.1,.2,.35,.5,.7),tepe=.05),tepe_ara=dict(atla=8.,seviye=(.1,.2,.35,.5,.7),tepe=.05,ara=.4))
def hz(a): return cozucu.hazirla(*a)
def tahminci(ad):
    import egitim; m=egitim.yukle_model(ad); return lambda X: egitim.tahmin_tam(m,X)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0=time.time(); kume='val'; ayar=sys.argv[1].split(','); A,D=o.akislar(kume),o.akislar(kume,disi=True); A={k:v[::3] for k,v in A.items()}; D={k:v[::2] for k,v in D.items()}
    for an in ayar:
        a={**cozucu.AYAR,**AY[an]}; is_=[(S[k],a) for S in (A,D) for k in A]
        with ProcessPoolExecutor(6) as p: H=list(p.map(hz,is_))
        for ad in sys.argv[2:]:
            f=tahminci(ad); R=[]
            for (S,_),(X,b) in zip(is_,H): _,d,p=cozucu.olc(S,b,f(X),a); R.append((d,p))
            n=len(A); print('==',ad,an,'esiksiz',[round(100*R[i][0].mean(),1) for i in range(n)],'parca',round(np.mean([len(x[0])/len(x[1]) for x in H]),1),f"{time.time()-t0:.0f}sn")
            for q in (-2,-2.5,-3,-3.5):
                print(f"  puan>={q:5}",' | '.join(f"{k} {100*(R[i][0]&(R[i][1]>=q)).mean():5.1f}/{100*(~R[i][0]&(R[i][1]>=q)).mean():4.1f}/{100*(R[n+i][1]>=q).mean():4.1f}" for i,k in enumerate(A)),flush=True)
    print("(dogru/yanlis/kalip disinda uydurma)")
