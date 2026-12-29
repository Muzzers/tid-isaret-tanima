"""TİD Sözlüğü'ndeki bütün kelime videolarından (3.400) nokta çıkarır: data/sozluk_noktalar/"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "ml"))
from extract_keypoints import work  # noqa: E402

VIDEO = KOK / "data/tid_sozluk_videolar/isaret"
CIKTI = KOK / "data/sozluk_noktalar"

if __name__ == "__main__":
    isler = [(v, CIKTI / f"{v.parent.name}_{v.stem}.npz") for v in sorted(VIDEO.glob("*/*.mp4"))]
    basla, hatalar = time.time(), []
    with Pool(8) as havuz:
        for n, (video, durum) in enumerate(havuz.imap_unordered(work, isler), 1):
            if durum.startswith("HATA"):
                hatalar.append((video, durum))
            if n % 200 == 0:
                print(n, "/", len(isler), round(time.time() - basla), "sn", flush=True)
    print("bitti", len(isler), "hata", hatalar, flush=True)
