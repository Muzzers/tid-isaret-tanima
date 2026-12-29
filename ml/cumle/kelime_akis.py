"""Sürekli kelime modu: kalıp kullanmadan, bir kayıttaki kelimeleri sırayla bulma.

    python ml/cumle/kelime_akis.py <model adı> ...

Eski kural (el inince böl) ile çözücüyü karşılaştırır: dizi tam doğru mu, kaç kelime hatalı?
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import akis
import akis_uret
import cozucu
import esik


def _hazirla(is_):
    return cozucu.hazirla(*is_)


def en_iyi_yol(dilim, parca, bos, log_p, ayar):
    """En yüksek puanlı bölünmedeki kelimeler; her parçada en olası kelime alınır."""
    en_iyi = [(0.0, [])]
    for j in range(1, dilim + 1):
        puan, kelimeler = en_iyi[j - 1]
        adaylar = [(puan - ayar["atla"] * bos[j - 1], kelimeler)]
        for sira, (i, bitis, _, _, sure) in enumerate(parca):
            if bitis == j:
                puan, kelimeler = en_iyi[i]
                yeni = puan + log_p[sira].max() + cozucu.sure_puani(sure, ayar)
                adaylar.append((yeni, kelimeler + [int(log_p[sira].argmax())]))
        en_iyi.append(max(adaylar, key=lambda a: a[0]))
    return en_iyi[dilim][1]


def kelime_hatasi(gercek, tahmin):
    """Gerçek diziye ulaşmak için gereken ekleme, silme ve değiştirme sayısı."""
    onceki = np.arange(len(tahmin) + 1)
    for i, g in enumerate(gercek):
        satir = [i + 1]
        for j, t in enumerate(tahmin):
            satir.append(min(satir[-1] + 1, onceki[j + 1] + 1, onceki[j] + (g != t)))
        onceki = satir
    return onceki[-1]


def _eski_kural(akislar, tahmin, **kural):
    bolumler = [[akis.girdi(v[a:b]) for a, b in akis.ayir(v, t, **kural)] for _, v, t in akislar]
    kelimeler = tahmin(np.stack(sum(bolumler, []))).argmax(1)
    sonuc, ilk = [], 0
    for b in bolumler:
        sonuc.append([int(k) for k in kelimeler[ilk : ilk + len(b)]])
        ilk += len(b)
    return sonuc


def main():
    akislar = akis_uret.akislar("val", disi=True)
    with ProcessPoolExecutor(5) as havuz:
        hazir = list(havuz.map(_hazirla, [(s, cozucu.UYGULAMA) for s in akislar.values()]))
    for ad in sys.argv[1:]:
        tahmin = esik.tahminci(ad)
        tablo = {}
        for (kosul, akis_listesi), (x, bilgi) in zip(akislar.items(), hazir):
            log_p = np.log(tahmin(x) + 1e-4)
            yontem = {
                "eski": _eski_kural(akis_listesi, tahmin),
                "b.4": _eski_kural(akis_listesi, tahmin, bosluk=0.4, en_az=8),
            }
            for atla in (2.0, 8.0):
                ayar = {**cozucu.UYGULAMA, "atla": atla}
                yontem[f"cozucu{atla:.0f}"] = [
                    en_iyi_yol(dilim, parca, bos, log_p[ilk : ilk + len(parca)], ayar)
                    for dilim, parca, bos, ilk in bilgi
                ]
            gercek = [list(a[0]) for a in akis_listesi]
            for y, bulunan in yontem.items():
                tam = 100 * np.mean([g == b for g, b in zip(gercek, bulunan)])
                hata = 100 * sum(kelime_hatasi(g, b) for g, b in zip(gercek, bulunan)) / sum(map(len, gercek))
                tablo.setdefault(y, []).append(f"{kosul} {tam:5.1f}/{hata:5.1f}")
        print("==", ad, "(dizi tam dogru / kelime hata orani)")
        for y, satir in tablo.items():
            print(f"  {y:8}", " | ".join(satir))


if __name__ == "__main__":
    main()
