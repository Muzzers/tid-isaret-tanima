"""Çözücünün kendi ürettiği parçalardan eğitim örnekleri.

Parça tek bir işareti kapsıyorsa etiketi o kelime, kapsamıyorsa 226 ("tek bir işaret değil"); arada kalanlar atılır.
Kare hızı yüksek tutulur, seyreltmeyi eğitimdeki artırma yapar. Çıktı: data/onbellek/akis2_{train,val}.npz
"""

import numpy as np

import akis
import cozucu
from dayaniklilik import dinlenmesiz, dugmeye_uzanan
from parca_veri import RED, kaydet

AYAR = {**cozucu.UYGULAMA, "pay": 7}
# (işaretler arası süre, eller inmeden mi); akıcı kayıtlar iki kat sık seçilir
KOSULLAR = [((0, 0.3), False), ((0.3, 1.0), False), ((0.12, 0.5), True), ((0.12, 0.5), True)]


def _etiket(bas, son, sinirlar, kelimeler):
    """Parçanın etiketi; belirsizse None."""
    ortusme = [max(0, min(son, e) - max(bas, s)) / max(e - s, 0.1) for s, e in sinirlar]
    en_cok = int(np.argmax(ortusme))
    diger = max([o for i, o in enumerate(ortusme) if i != en_cok], default=0)
    if ortusme[en_cok] >= 0.8 and diger <= 0.2:
        return int(kelimeler[en_cok])
    if diger >= 0.4 or ortusme[en_cok] <= 0.5:
        return RED
    return None


def uret(is_):
    kume, islem_no, adet = is_
    veri = akis.Veri(kume)
    rng = np.random.default_rng([11, islem_no, len(kume)])
    kisiler = sorted(set(veri.kisi))
    kisinin_klipleri = {k: np.where(veri.kisi == k)[0] for k in kisiler}
    ornekler, etiketler = [], []
    while len(ornekler) < adet:
        klip_no = rng.choice(kisinin_klipleri[rng.choice(kisiler)], rng.choice([1, 2, 3, 4], p=[0.1, 0.35, 0.35, 0.2]))
        duraklama, akici = KOSULLAR[rng.integers(4)]
        klipler = [veri.klip(i) for i in klip_no]
        kareler, zaman, sinirlar = akis.akis_kur(klipler, rng, duraklama, (18.0, 30.0), False, akici)
        bozma = rng.random()
        if bozma < 0.3:
            kareler, zaman = dinlenmesiz(kareler, zaman)
        elif bozma < 0.45:
            kareler, zaman = dugmeye_uzanan(kareler, zaman, rng)
        for _, _, bas, son, _ in cozucu.parcalar(kareler, zaman, AYAR)[1]:
            etiket = _etiket(zaman[bas], zaman[son - 1], sinirlar, veri.y[klip_no])
            if etiket is None or (etiket == RED and rng.random() < 0.35):  # olumsuzlar çok, bir kısmı atılır
                continue
            if son - bas >= 8:
                ornekler.append(kareler[bas:son].astype(np.float16))
                etiketler.append(etiket)
    return ornekler[:adet], etiketler[:adet]


if __name__ == "__main__":
    kaydet("akis2", uret, "train", 7000)
    kaydet("akis2", uret, "val", 1100)
