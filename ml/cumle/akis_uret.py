"""Benzetim akışlarını üretir: kalıba uyan (disi=False) ya da kalıp dışı (disi=True) işaret dizileri."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis

# koşul: (işaretler arası süre, görüntü bozuk mu, eller inmeden mi)
KOSULLAR = {
    "hizli": ((0, 0.3), False, False),
    "normal": ((0.3, 1.0), False, False),
    "normal_bozuk": ((0.3, 1.0), True, False),
    "akici": ((0.2, 0.45), False, True),
    "akici_bozuk": ((0.2, 0.45), True, True),
}
PARCA = 4  # her koşul dört işlemde paralel üretilir


def _uret(is_):
    kume, kosul, parca, tekrar, disi = is_
    veri = akis.Veri(kume)
    rng = np.random.default_rng([parca, sum(map(ord, kosul))])
    kur = akis.disi_kur if disi else akis.cumle_kur
    diziler = kur(veri, np.random.default_rng(5), tekrar)[parca::PARCA]
    duraklama, bozuk, akici = KOSULLAR[kosul]
    sonuc = []
    for isaretler, klipler in diziler:
        kareler, zaman, _ = akis.akis_kur([veri.klip(i) for i in klipler], rng, duraklama, (8.0, 14.0), bozuk, akici)
        sonuc.append((isaretler, kareler, zaman))
    return sonuc


def akislar(kume, tekrar=1, disi=False):
    """{koşul: [(işaretler, kareler, zaman)]}"""
    isler = [(kume, kosul, parca, tekrar, disi) for kosul in KOSULLAR for parca in range(PARCA)]
    with ProcessPoolExecutor(6) as havuz:
        sonuc = list(havuz.map(_uret, isler))
    return {k: sum(sonuc[PARCA * i : PARCA * (i + 1)], []) for i, k in enumerate(KOSULLAR)}
