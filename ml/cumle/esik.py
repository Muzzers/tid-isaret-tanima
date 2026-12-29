"""Cümle kabul eşiğini seçmek için doğrulama kümesinde ölçüm.

    python ml/cumle/esik.py tepe <model adı> ...

Her eşikte üç oran yazılır: doğru cümle / yanlış cümle / kalıp dışı dizide cümle uydurma.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis_uret
import cozucu

SEVIYE = (0.1, 0.2, 0.35, 0.5, 0.7)
AYARLAR = {
    "temel": {**cozucu.AYAR, "atla": 8.0, "seviye": SEVIYE},
    "tepe": cozucu.UYGULAMA,
    "tepe_ara": {**cozucu.AYAR, "atla": 8.0, "seviye": SEVIYE, "tepe": 0.05, "ara": 0.4, "uzun": 1.5},
}


def _hazirla(is_):
    return cozucu.hazirla(*is_)


def tahminci(ad):
    import egitim

    model = egitim.yukle_model(ad)
    return lambda x: egitim.tahmin_tam(model, x)


def yuzde(maske):
    return 100 * maske.mean()


def main():
    basla = time.time()
    kalip = {k: v[::3] for k, v in akis_uret.akislar("val").items()}
    kalip_disi = {k: v[::2] for k, v in akis_uret.akislar("val", disi=True).items()}
    n = len(kalip)
    for ayar_adi in sys.argv[1].split(","):
        ayar = AYARLAR[ayar_adi]
        isler = [(kume[k], ayar) for kume in (kalip, kalip_disi) for k in kalip]
        with ProcessPoolExecutor(6) as havuz:
            hazir = list(havuz.map(_hazirla, isler))
        parca_sayisi = np.mean([len(x) / len(bilgi) for x, bilgi in hazir])
        for ad in sys.argv[2:]:
            tahmin = tahminci(ad)
            sonuc = [cozucu.olc(s, bilgi, tahmin(x), ayar) for (s, _), (x, bilgi) in zip(isler, hazir)]
            esiksiz = [round(yuzde(dogru), 1) for dogru, _ in sonuc[:n]]
            print(
                "==", ad, ayar_adi, "esiksiz", esiksiz, "parca", round(parca_sayisi, 1), f"{time.time() - basla:.0f}sn"
            )
            for esik in (-2, -2.5, -3, -3.5):
                satir = []
                for i, kosul in enumerate(kalip):
                    dogru, puan = sonuc[i]
                    kabul = puan >= esik
                    uydurma = sonuc[n + i][1] >= esik
                    satir.append(
                        f"{kosul} {yuzde(dogru & kabul):5.1f}/{yuzde(~dogru & kabul):4.1f}/{yuzde(uydurma):4.1f}"
                    )
                print(f"  puan>={esik:5}", " | ".join(satir), flush=True)
    print("(dogru/yanlis/kalip disinda uydurma)")


if __name__ == "__main__":
    main()
