"""Eğitim için akış parçaları (30 FPS).

Olumlu örnek: akıştaki tek bir işaret, sınırları gevşek. Olumsuz örnek (226. sınıf, "tek bir işaret değil"): birden çok,
yarım ya da iki işaretin arasında kalan parça. Çıktı: data/onbellek/akis_{train,val}.npz
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis

RED = 226
ISLEM = 6


def _birlestir(veri, klip_no, akici, rng):
    """Klipleri birleştirir. Döner: kareler, [(baş, son, kelime)]; el yeterince görünmüyorsa None."""
    bolumler, yerler, uzunluk, onceki = [], [], 0, None
    for sira, no in enumerate(klip_no):
        klip = veri.klip(no)
        e = np.where(akis.etkin(klip))[0]
        if len(e) < 8:
            return None
        bas, son = e[0], e[-1] + 1
        if akici:
            ilk = max(bas - rng.integers(0, 4), 0) if sira else 0
            bitis = min(son + rng.integers(0, 4), len(klip)) if sira + 1 < len(klip_no) else len(klip)
            klip, bas, son = klip[ilk:bitis], bas - ilk, son - ilk
        if onceki is not None:
            n = int(30 * (rng.uniform(0.12, 0.5) if akici else rng.uniform(0, 0.8)))
            oran = np.linspace(0, 1, n + 2)[1:-1, None]
            agirlik = oran if akici else np.clip((oran - 0.3) / 0.4, 0, 1)
            ara = akis.gorunmeyen_eli_sil(akis.gecis(onceki, klip[0], oran, agirlik))
            bolumler.append(ara.astype(np.float32))
            uzunluk += n
        yerler.append((uzunluk + bas, uzunluk + son, int(veri.y[no])))
        bolumler.append(klip)
        uzunluk += len(klip)
        onceki = klip[-1]
    return np.concatenate(bolumler), yerler


def _olumsuz_aralik(ilk, ikinci, rng):
    """Ardışık iki işaretten, tek bir işaret sayılmayacak bir aralık."""
    (a, b, _), (p, q, _) = ilk, ikinci
    tur = rng.random()
    sure1, sure2 = b - a, q - p
    if tur < 0.55:  # iki işaret birlikte
        return a + rng.uniform(-0.2, 0.35) * sure1, q - rng.uniform(-0.2, 0.35) * sure2
    if tur < 0.85:  # birinin sonu, diğerinin başı
        return a + rng.uniform(0.55, 0.9) * sure1, p + rng.uniform(0.1, 0.45) * sure2
    parca = rng.uniform(0.2, 0.45) * sure1  # işaretin yalnızca başı ya da sonu
    bas = rng.choice([a, b - parca])
    return bas, bas + parca


def uret(is_):
    kume, islem_no, adet = is_
    veri = akis.Veri(kume)
    rng = np.random.default_rng([7, islem_no, len(kume)])
    kisiler = sorted(set(veri.kisi))
    kisinin_klipleri = {k: np.where(veri.kisi == k)[0] for k in kisiler}
    ornekler, etiketler = [], []
    while len(ornekler) < adet:
        klip_no = rng.choice(kisinin_klipleri[rng.choice(kisiler)], rng.choice([2, 3]))
        birlesik = _birlestir(veri, klip_no, rng.random() < 0.5, rng)
        if birlesik is None:
            continue
        kareler, yerler = birlesik
        araliklar = [(a - rng.integers(-2, 13), b + rng.integers(-2, 13), kelime) for a, b, kelime in yerler]
        araliklar += [(*_olumsuz_aralik(x, y, rng), RED) for x, y in zip(yerler, yerler[1:])]
        for bas, son, etiket in araliklar:
            bas, son = max(int(bas), 0), min(int(son), len(kareler))
            if son - bas >= 8:
                ornekler.append(kareler[bas:son].astype(np.float16))
                etiketler.append(etiket)
    return ornekler, etiketler


def kaydet(dosya, uretici, kume, adet):
    """Üreticiyi paralel çalıştırır, sonucu Veri/Havuz biçiminde yazar."""
    with ProcessPoolExecutor(ISLEM) as havuz:
        sonuc = list(havuz.map(uretici, [(kume, no, adet) for no in range(ISLEM)]))
    ornekler = sum((x for x, _ in sonuc), [])
    y = np.array(sum((e for _, e in sonuc), []))
    boy = np.array([len(x) for x in ornekler])
    np.savez(akis.KOK / f"data/onbellek/{dosya}_{kume}.npz", x=np.concatenate(ornekler), boy=boy, y=y)
    print(kume, len(y), "olumsuz", (y == RED).sum(), "kare", boy.sum())


if __name__ == "__main__":
    kaydet("akis", uret, "train", 6500)
    kaydet("akis", uret, "val", 1300)
