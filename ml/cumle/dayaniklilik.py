"""Çözücü beklenmedik kayıtlarda ne yapıyor?

    python ml/cumle/dayaniklilik.py <model adı> ...

Denenenler: başında ve sonunda dinlenme olmayan kayıt, düğmeye uzanan el, yavaş ve hızlı işaretleme.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis
import akis_uret
import cozucu
import esik


def dinlenmesiz(kareler, zaman):
    """Kaydı elin kalktığı kısma kırpar."""
    e = np.where(akis.etkin(kareler, 1.1))[0]
    if len(e) < 3:
        return kareler, zaman
    bas, son = max(e[0] - 2, 0), min(e[-1] + 3, len(kareler))
    return kareler[bas:son], zaman[bas:son]


def dugmeye_uzanan(kareler, zaman, rng):
    """İlk ve son 6 karede, telefona uzanan bir el ekler."""
    kareler = kareler.copy()
    for dilim in (slice(0, 6), slice(len(kareler) - 6, len(kareler))):
        bolum = kareler[dilim]
        n = len(bolum)
        yer = np.stack([np.full((n, 21), 0.3), np.repeat(np.linspace(2.2, 1.6, n)[:, None], 21, 1)], -1)
        bolum[:, 42:84] = (rng.normal(0, 0.6, (1, 21, 2)) + yer).reshape(n, 42)
        bolum[:, 99] = 1
    return kareler, zaman


BOZMALAR = {
    "asil": lambda v, t, rng: (v, t),
    "kisa": lambda v, t, rng: dinlenmesiz(v, t),
    "dugme": dugmeye_uzanan,
    "yavas14": lambda v, t, rng: (v, t * 1.4),
    "hizli07": lambda v, t, rng: (v, t * 0.7),
}


def _hazirla(is_):
    bozma, akislar = is_
    rng = np.random.default_rng(1)
    bozuk = [(isaretler, *BOZMALAR[bozma](v, t, rng)) for isaretler, v, t in akislar]
    return bozuk, cozucu.hazirla(bozuk, cozucu.UYGULAMA)


def main():
    kalip, kalip_disi = akis_uret.akislar("val"), akis_uret.akislar("val", disi=True)
    satirlar = [(kosul, bozma) for kosul in ("normal", "akici_bozuk") for bozma in BOZMALAR]
    isler = []
    for kosul, bozma in satirlar:
        isler += [(bozma, kalip[kosul][::4]), (bozma, kalip_disi[kosul][::3])]
    with ProcessPoolExecutor(6) as havuz:
        hazir = list(havuz.map(_hazirla, isler))
    for ad in sys.argv[1:]:
        tahmin = esik.tahminci(ad)
        sonuc = [cozucu.olc(s, bilgi, tahmin(x), cozucu.UYGULAMA) for s, (x, bilgi) in hazir]
        print("==", ad, "(dogru/yanlis/uydurma, puan>=-2.5)")
        for i, (kosul, bozma) in enumerate(satirlar):
            dogru, puan = sonuc[2 * i]
            kabul, uydurma = puan >= -2.5, sonuc[2 * i + 1][1] >= -2.5
            oranlar = [esik.yuzde(dogru & kabul), esik.yuzde(~dogru & kabul), esik.yuzde(uydurma)]
            print(f"  {kosul:12}{bozma:8} {oranlar[0]:5.1f}/{oranlar[1]:4.1f}/{oranlar[2]:4.1f}")


if __name__ == "__main__":
    main()
