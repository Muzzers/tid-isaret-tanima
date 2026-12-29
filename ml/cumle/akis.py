"""Canlı kullanımın benzetimi.

Aynı kişinin tek kelimelik AUTSL klipleri aralarında duraklamayla birleştirilir, telefonun kare hızına indirilir ve
uygulamadaki kurallarla (SegmentTracker.kt, kırpma, 64 kareye örnekleme) işlenir. Model işaretlerin nerede başlayıp
bittiğini bilmez.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "ml"))
import kaliplar  # noqa: E402  (yol yukarıda ekleniyor)


def _cumleleri_oku():
    """{işaret numaraları: cümle}; doğrulanmamış kalıplar alınmaz."""
    with open(KOK / "docs/SignList_ClassId_TR_EN.csv", encoding="utf-8-sig") as f:
        numara = {r["TR"]: int(r["ClassId"]) for r in csv.DictReader(f)}
    veri = json.loads((KOK / "ml/kaliplar.json").read_text(encoding="utf-8"))
    veri["kaliplar"] = [k for k in veri["kaliplar"] if not k.get("supheli")]
    return {tuple(numara[w] for w in isaretler): cumle for isaretler, cumle, _ in kaliplar.ac(veri)}


CUMLE = _cumleleri_oku()
UZUNLUGA_GORE = {n: np.array([c for c in CUMLE if len(c) == n]) for n in {len(c) for c in CUMLE}}


class Veri:
    """data/onbellek/<ad>.npz: değişken uzunluktaki klipler tek dizide art arda durur."""

    def __init__(self, ad):
        d = dict(np.load(KOK / f"data/onbellek/{ad}.npz"))
        self.x = d["x"].astype(np.float32)
        self.boy = d["boy"]
        self.y = d["y"]
        self.bas = np.cumsum(self.boy) - self.boy
        self.kisi = np.array([a.split("_")[0] for a in d["ad"]])
        self.yer = {}  # (kişi, kelime) -> klip numaraları
        for i, (kisi, kelime) in enumerate(zip(self.kisi, self.y)):
            self.yer.setdefault((kisi, int(kelime)), []).append(i)

    def klip(self, i):
        return self.x[self.bas[i] : self.bas[i] + self.boy[i]]


def etkin(kareler, sinir=1.0):
    """En az bir el, omuzların `sinir` omuz genişliği altından yukarıda mı?"""
    sol = (kareler[:, 98] > 0.5) & (kareler[:, 1] < sinir)
    sag = (kareler[:, 99] > 0.5) & (kareler[:, 43] < sinir)
    return sol | sag


def gorunmeyen_eli_sil(kareler):
    kareler[:, :42] *= kareler[:, 98:99]
    kareler[:, 42:84] *= kareler[:, 99:]
    return kareler


def gecis(onceki, sonraki, oran, agirlik):
    """İki kare arasında ara kareler; el görünürlüğü ortada değişir."""
    ara = onceki * (1 - agirlik) + sonraki * agirlik
    ara[:, 98:] = np.where(oran < 0.5, onceki[98:], sonraki[98:])
    return ara


def _bekleme(onceki, sonraki, n, rng):
    """El dinlenirken geçen n kare: yumuşak geçiş ve küçük oynamalar."""
    oran = np.linspace(0, 1, n + 2)[1:-1, None]
    ara = gecis(onceki, sonraki, oran, np.clip((oran - 0.3) / 0.4, 0, 1))
    ara[:, :98] += rng.normal(0, 0.005, (n, 98))
    return gorunmeyen_eli_sil(ara).astype(np.float32)


def _dinlenmeyi_kes(klipler):
    """Akıcı işaretlemede eller arada inmez: ilk klibin başı ve son klibin sonu dışındaki dinlenme atılır."""
    sonuc = []
    for i, klip in enumerate(klipler):
        e = np.where(etkin(klip))[0]
        bas, son = (e[0], e[-1] + 1) if len(e) > 5 else (0, len(klip))
        sonuc.append(klip[(bas if i else 0) : (son if i + 1 < len(klipler) else len(klip))])
    return sonuc


def _goruntuyu_boz(v, rng):
    """El kaybı, titreme ve kamera açısı."""
    gorunen = v[:, 98:] * (rng.random((len(v), 2)) > rng.uniform(0, 0.3))
    v[:, :98] += rng.normal(0, rng.uniform(0, 0.04), (len(v), 98))
    v[:, 1:98:2] *= rng.uniform(0.75, 1.25)
    v[:, 98:] = gorunen
    return gorunmeyen_eli_sil(v)


def akis_kur(klipler, rng, duraklama, fps, bozuk, akici=False):
    """Klipleri tek kayıtta birleştirir. Döner: kareler, zaman (sn), her işaretin gerçek (baş, son) zamanı.

    duraklama: işaretler arasındaki en az ve en çok süre (sn). Kayıt 30 FPS kurulur, sonra `fps` aralığına indirilir.
    """
    if akici:
        klipler = _dinlenmeyi_kes(klipler)
    bolumler = [_bekleme(klipler[0][0], klipler[0][0], 20, rng)]
    sinirlar = []
    for i, klip in enumerate(klipler):
        sonuncu = i + 1 == len(klipler)
        e = np.where(etkin(klip))[0]
        ilk = sum(map(len, bolumler))
        bas, son = (ilk + e[0], ilk + e[-1]) if len(e) else (ilk, ilk + len(klip))
        sinirlar.append((bas / 30, son / 30))
        bolumler.append(klip)
        sonraki = klip[-1] if sonuncu else klipler[i + 1][0]
        bolumler.append(_bekleme(klip[-1], sonraki, int(30 * (1.5 if sonuncu else rng.uniform(*duraklama))), rng))
    v = np.concatenate(bolumler)

    hiz = rng.uniform(*fps)
    zaman = np.cumsum(rng.uniform(0.8, 1.2, int(len(v) / 30 * hiz * 1.3)) / hiz)  # kareler tam eşit aralıklı gelmez
    zaman = zaman[zaman < (len(v) - 1) / 30]
    v = v[(zaman * 30).round().astype(int)].copy()
    return (_goruntuyu_boz(v, rng) if bozuk else v), zaman, sinirlar


def ayir(kareler, zaman, on=8, basla=2, bosluk=0.6, en_cok=6.0, en_az=12):
    """SegmentTracker.kt'deki kural: el kalkınca bölüm açılır, `bosluk` saniye inik kalınca kapanır."""
    etkinlik = etkin(kareler)
    bolumler, onceki, art_arda, acik = [], [], 0, False
    for i in range(len(kareler)):
        if not acik:
            onceki = (onceki + [i])[-on:]
            art_arda = art_arda + 1 if etkinlik[i] else 0
            if art_arda >= basla:
                acik, ilk_kare = True, onceki[0]
                son_etkin = acilis = zaman[i]
            continue
        if etkinlik[i]:
            son_etkin = zaman[i]
        if zaman[i] - son_etkin >= bosluk or zaman[i] - acilis >= en_cok:
            if i + 1 - ilk_kare >= en_az:
                bolumler.append((ilk_kare, i + 1))
            acik, onceki, art_arda = False, [], 0
    return bolumler


def girdi(kareler):
    """Model girdisi: elin göründüğü kısma kırpar (CameraPlatformView.kirp), 64 kareye örnekler."""
    el_var = np.where((kareler[:, 98:] > 0.5).any(1))[0]
    if len(el_var):
        kirpik = kareler[max(el_var[0] - 1, 0) : min(el_var[-1] + 2, len(kareler))]
        if len(kirpik) >= 8:
            kareler = kirpik
    konum = np.linspace(0, len(kareler) - 1, 64)
    alt = np.floor(konum).astype(int)
    ust = np.minimum(alt + 1, len(kareler) - 1)
    agirlik = (konum - alt)[:, None]
    sonuc = kareler[alt] * (1 - agirlik) + kareler[ust] * agirlik
    sonuc[:, 98:] = sonuc[:, 98:] > 0.5
    return sonuc.astype(np.float32)


def coz(olasilik, esik=0.10):
    """Önceki sürümün kuralı: işaret sayısı belliyken en olası cümle, eşiği geçmezse None."""
    if len(olasilik) not in UZUNLUGA_GORE:
        return None
    adaylar = UZUNLUGA_GORE[len(olasilik)]
    log_p = np.log(olasilik + 1e-6)
    puan = sum(log_p[j, adaylar[:, j]] for j in range(len(olasilik))) / len(olasilik)
    en_iyi = puan.argmax()
    return tuple(adaylar[en_iyi]) if puan[en_iyi] >= np.log(esik) else None


def cumle_kur(veri, rng, tekrar):
    """Her kişi için, bütün kelimelerini yaptığı cümleler: [(işaretler, klip numaraları)]."""
    sonuc = []
    for kisi in sorted(set(veri.kisi)):
        for cumle in CUMLE:
            if all((kisi, w) in veri.yer for w in cumle):
                sonuc += [(cumle, [int(rng.choice(veri.yer[kisi, w])) for w in cumle]) for _ in range(tekrar)]
    return sonuc


def disi_kur(veri, rng, tekrar):
    """Kalıp dışı 1-3 işaretlik diziler: yarısı 226 kelimeden, yarısı kalıplarda geçen kelimelerden."""
    kalip_kelimeleri = {w for c in CUMLE for w in c}
    sonuc = []
    for kisi in sorted(set(veri.kisi)):
        hepsi = sorted({kelime for k, kelime in veri.yer if k == kisi})
        kaliptakiler = [w for w in hepsi if w in kalip_kelimeleri]
        adet = 0
        while adet < 150 * tekrar:
            kaynak = kaliptakiler if rng.random() < 0.5 else hepsi
            dizi = tuple(int(w) for w in rng.choice(kaynak, rng.choice([1, 2, 3], p=[0.2, 0.5, 0.3])))
            if dizi not in CUMLE:
                sonuc.append((dizi, [int(rng.choice(veri.yer[kisi, w])) for w in dizi]))
                adet += 1
    return sonuc
