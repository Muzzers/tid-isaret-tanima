"""Sozlukteki butun kelime videolarindan (3.400) nokta cikarir."""
import sys, time
from multiprocessing import Pool
from pathlib import Path
K = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(K / "ml"))
from extract_keypoints import work
V = K / "data/tid_sozluk_videolar/isaret"
O = K / "data/sozluk_noktalar"
if __name__ == "__main__":
    isler = [(v, O / f"{v.parent.name}_{v.stem}.npz") for v in sorted(V.glob("*/*.mp4"))]
    t = time.time(); hata = []
    with Pool(8) as p:
        for n, (s, d) in enumerate(p.imap_unordered(work, isler), 1):
            if d.startswith("HATA"): hata.append((s, d))
            if n % 200 == 0: print(n, len(isler), round(time.time() - t), "sn", flush=True)
    print("bitti", len(isler), "hata", hata, flush=True)
