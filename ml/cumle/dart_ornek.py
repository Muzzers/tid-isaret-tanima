"""Dart cozucusu ayni sonucu veriyor mu: ornek akislar + beklenen parcalar/cumleler (JSON)."""
import json, sys, numpy as np, akis, cozucu, akis_uret as o, esik as r14
if __name__=='__main__':
    a0={**cozucu.AYAR,**r14.AY['tepe']}; a1={**a0,'uzun':1.5,'ara':.6}; A=o.akislar('val'); D=o.akislar('val',disi=True); f=r14.tahminci(sys.argv[1]); S=[x for k in A for x in A[k][3::300]]+[x for k in D for x in D[k][5::450]]; out=[]
    for a,ek,(s,v,t) in [(a,e,x) for a,e in ((a0,False),(a1,True)) for x in S]:
        h=np.full(len(v),9.,np.float32)
        for e,b in ((98,1),(99,43)): h=np.where(v[:,e]>.5,np.minimum(h,v[:,b]),h)
        n,P,bos=cozucu.parcalar(v,t,a); L=f(np.stack([akis.girdi(v[x:y]) for _,_,x,y,_ in P])); L=np.where(L<5e-4,0,np.round(L,4))
        e,p=cozucu.coz(n,P,bos,np.log(L+a['eps']),a)
        out.append(dict(ek=ek,y=[float(x) for x in h],t=[float(x) for x in t],dilim=n,parca=[[int(q) for q in x[:4]]+[float(x[4])] for x in P],p=[{str(i):float(x[i]) for i in np.where(x>0)[0]} for x in L],cumle=' '.join(map(str,cozucu.CS[e])),puan=p))
    json.dump(out,open(akis.K/'app/test/cozucu_ornek.json','w')); print(len(out),'ornek')
