"""SON TEST (AUTSL test kumesi, egitimde olmayan 6 kisi). Ayarlar onceden val ile secildi; burada hicbir sey secilmez.
    python ml/cumle/son_test.py hazirla            test girdileri ve benzetim cumleleri (bir kez)
    python ml/cumle/son_test.py torch <ad> ...     checkpoints/<ad>.pt tahminleri
    python ml/cumle/son_test.py tahmin <ad>=<yol>  .tflite tahminleri (TensorFlow ortami)
    python ml/cumle/son_test.py olc test -2.8 <ad> ...   SONUC.md + SONUC.json
"""
import sys, pickle, json, numpy as np
from pathlib import Path
K=Path(__file__).resolve().parents[2]; C=K/'cikti'; C.mkdir(exist_ok=True); is_=sys.argv[1]
if is_=='tahmin':
    import tensorflow as tf; from concurrent.futures import ThreadPoolExecutor
    G=dict(np.load(C/'son_girdi.npz'))
    for a in sys.argv[2:]:
        ad,yol=a.split('=',1); blob=Path(yol).read_bytes(); P={}
        def kos(X):
            it=tf.lite.Interpreter(model_content=blob,num_threads=1); it.allocate_tensors(); i,o=it.get_input_details()[0]['index'],it.get_output_details()[0]['index']; z=[]
            for x in X: it.set_tensor(i,x[None]); it.invoke(); z.append(it.get_tensor(o)[0].copy())
            return np.array(z,float)
        for k in G:
            if k in ('y','ad'): continue
            with ThreadPoolExecutor(6) as p: z=np.concatenate(list(p.map(kos,[q for q in np.array_split(G[k],24) if len(q)])))
            z=np.exp(z-z.max(1,keepdims=True)); P[k]=(z/z.sum(1,keepdims=True))[:,:226]
        pickle.dump(P,open(C/f'son_P_{ad}.pkl','wb')); print(ad,{k:v.shape for k,v in P.items()},flush=True)
    sys.exit()
if is_=='torch':
    import egitim; G=dict(np.load(C/'son_girdi.npz'))
    for ad in sys.argv[2:]:
        m=egitim.yukle_model(ad); pickle.dump({k:egitim.tahmin_tam(m,G[k]).astype(float) for k in G if k not in ('y','ad')},open(C/f'son_P_{ad}.pkl','wb')); print('tahmin bitti:',ad,flush=True)
    sys.exit()
import akis, cozucu, akis_uret as o, esik as r14, kelime_akis as k19, dayaniklilik as k21
from concurrent.futures import ProcessPoolExecutor
AY={**cozucu.AYAR,**r14.AY['tepe']}; AE={**AY,'uzun':1.5,'ara':.6}
def hz(a):
    tur,S,k=a
    if k!='asil': return k21.hz((k,S,AY))[1] if tur=='coz' else None
    if tur in ('coz','ek'): return cozucu.hazirla(S,AY if tur=='coz' else AE)
    X=[];B=[]
    for s,v,t in S:
        z=[]
        for a_,b_ in akis.ayir(v,t,**({} if tur=='eski' else dict(bosluk=.6,enaz=8))):
            w,u=v[a_:b_],t[a_:b_]
            if tur=='eski': z.append(len(X)); X.append(akis.girdi(w)); continue
            n,P,bos=cozucu.parcalar(w,u,AY); z.append((n,P,bos,len(X))); X+=[akis.girdi(w[x:y]) for _,_,x,y,_ in P]
        B.append(z)
    return np.stack(X),B
if __name__=='__main__':
    kume=sys.argv[2] if len(sys.argv)>2 else 'test'
    if is_=='hazirla':
        V,D=o.akislar(kume),o.akislar(kume,disi=True); IS=[(t,g,k) for k in V for t,g in (('eski','V'),('coz','V'),('ek','V'),('eski','D'),('coz','D'),('ek','D'),('kelime','D'))]
        with ProcessPoolExecutor(3) as p: R=list(p.map(hz,[(t,(V if g=='V' else D)[k],'asil') for t,g,k in IS]))
        d=dict(np.load(K/f'data/onbellek/{kume}.npz')); S=dict(np.load(K/'data/onbellek/sozluk.npz')); oo=(S['y']>=226)&(S['y']%2==1)
        G={f'{t}_{g}_{k}':x for (t,g,k),(x,_) in zip(IS,R)}; np.savez(C/'son_girdi.npz',**G,sabit=d['sabit'],ayna=d['ayna'],karma=d['karma'],oov=S['sabit'][oo],y=d['y'],ad=d['ad'])
        pickle.dump((V,D,{f'{t}_{g}_{k}':b for (t,g,k),(_,b) in zip(IS,R)}),open(C/'son_bilgi.pkl','wb')); print({k:len(v) for k,v in G.items()})
    else:
        V,D,B=pickle.load(open(C/'son_bilgi.pkl','rb')); G=np.load(C/'son_girdi.npz'); y=G['y']; SO={}; E=float(sys.argv[3])
        for ad in sys.argv[4:]:
            P=pickle.load(open(C/f'son_P_{ad}.pkl','rb')); s={k:round(100*(P[k].argmax(1)==y).mean(),2) for k in ('sabit','ayna','karma')}; g=P['sabit'].max(1)
            s['kabul_.6']=round(100*(g>=.6).mean(),1); s['kabulde_dogru']=round(100*(P['sabit'].argmax(1)==y)[g>=.6].mean(),1); s['bilinmeyeni_kelime_sanma']=round(100*(P['oov'].max(1)>=.6).mean(),1)
            for k in V:
                def iki(S_,g_):
                    (_,d1,p1),(_,d2,p2)=[cozucu.olc(S_,B[f'{u}_{g_}_{k}'],P[f'{u}_{g_}_{k}'],a) for u,a in (('coz',AY),('ek',AE))]
                    g=(p1>=E)|(p1>=p2); return np.where(g,d1,d2),np.where(g,p1,p2)
                def eski(g_):
                    S=(V if g_=='V' else D)[k]; Q=P[f'eski_{g_}_{k}']; return S,[Q[z] if len(z) else np.zeros((0,226)) for z in B[f'eski_{g_}_{k}']]
                S,q=eski('V'); c=[akis.coz(x) if len(x) else None for x in q]; ok=[x is not None and akis.CUMLE[x]==akis.CUMLE[tuple(a[0])] for x,a in zip(c,S)]
                S2,q2=eski('D'); u=[akis.coz(x) is not None if len(x) else False for x in q2]; kel=[list(a[0])==[int(z) for z in x.argmax(1)] if len(x) else False for x,a in zip(q2,S2)]
                d,p=iki(V[k],'V'); _,r=iki(D[k],'D'); Q=P[f'kelime_D_{k}']
                h=[sum((k19.yol(n,pr,bos,np.log(Q[b:b+len(pr)]+1e-4),AY) for n,pr,bos,b in z),[]) for z in B[f'kelime_D_{k}']]
                f=lambda x: round(100*float(np.mean(x)),1)
                s[k]=dict(eski_cumle=f(ok),eski_yanlis=f([x is not None and not b for x,b in zip(c,ok)]),eski_uydurma=f(u),yeni_cumle=f(d&(p>=E)),yeni_yanlis=f(~d&(p>=E)),yeni_uydurma=f(r>=E),eski_kelime=f(kel),yeni_kelime=f([list(a[0])==x for x,a in zip(h,D[k])]))
            SO[ad]=s; print('==',ad,{a:b for a,b in s.items() if not isinstance(b,dict)}); [print(f"   {k:13}",s[k]) for k in V]
        json.dump(SO,open(K/'SONUC.json','w'),indent=1,default=float)
        ref=K/'ml/cumle/referans.json'; T={**(json.loads(ref.read_text(encoding='utf-8')) if ref.exists() else {}),**SO}
        TEK=dict(sabit='doğruluk',ayna='ayna görüntü',karma='zor koşul',bilinmeyeni_kelime_sanma='bilmediğini kelime sanma'); CU=dict(yeni_cumle='doğru',yeni_yanlis='yanlış cümle',yeni_uydurma='kalıp dışından cümle uydurma',yeni_kelime='kelime dizisi doğru')
        m=['# Test sonucu (%)','','AUTSL test, eğitimde olmayan 6 kişi. Cümleler test kliplerinin birleştirilmesiyle kuruldu, gerçek kesintisiz işaretleme değildir.','','| model | '+' | '.join(TEK.values())+' |','|---'*(len(TEK)+1)+'|']
        m+=[f'| {a} | '+' | '.join(str(s[k]) for k in TEK)+' |' for a,s in T.items()]+['','| model | akış | '+' | '.join(CU.values())+' |','|---'*(len(CU)+2)+'|']
        m+=[f'| {a} | {k} | '+' | '.join(str(s[k][c]) for c in CU)+' |' for a,s in T.items() for k in V]
        (K/'SONUC.md').write_text('\n'.join(m)+'\n',encoding='utf-8'); print('SONUC.md yazildi')
