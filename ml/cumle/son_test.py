"""Son test: AUTSL test kümesi, eğitimde olmayan 6 kişi. Ayarlar önceden val ile seçildi, burada hiçbir şey seçilmez.

python ml/cumle/son_test.py hazirla                  test girdileri ve benzetim cümleleri (bir kez)
python ml/cumle/son_test.py torch <ad> ...           checkpoints/<ad>.pt tahminleri
python ml/cumle/son_test.py tahmin <ad>=<yol> ...    .tflite tahminleri (TensorFlow ortamı)
python ml/cumle/son_test.py olc test -2.8 <ad> ...   SONUC.md ve SONUC.json
"""

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[2]
CIKTI = KOK / "cikti"
GIRDI = CIKTI / "son_girdi.npz"
BILGI = CIKTI / "son_bilgi.pkl"
TUR = ("eski", "coz", "ek")  # önceki kural, çözücü, ek kesimli çözücü

TEK_ISARET = {
    "sabit": "doğruluk",
    "ayna": "ayna görüntü",
    "karma": "zor koşul",
    "bilinmeyeni_kelime_sanma": "bilmediğini kelime sanma",
}
CUMLE_SUTUNLARI = {
    "yeni_cumle": "doğru",
    "yeni_yanlis": "yanlış cümle",
    "yeni_uydurma": "kalıp dışından cümle uydurma",
    "yeni_kelime": "kelime dizisi doğru",
}


# --- tahmin -------------------------------------------------------------------------------------------------------


def _tflite_calistir(model, x):
    import tensorflow as tf

    yorumlayici = tf.lite.Interpreter(model_content=model, num_threads=1)
    yorumlayici.allocate_tensors()
    giris = yorumlayici.get_input_details()[0]["index"]
    cikis = yorumlayici.get_output_details()[0]["index"]
    sonuc = []
    for ornek in x:
        yorumlayici.set_tensor(giris, ornek[None])
        yorumlayici.invoke()
        sonuc.append(yorumlayici.get_tensor(cikis)[0].copy())
    return np.array(sonuc, float)


def tflite_olasilik(model, x):
    parcalar = [p for p in np.array_split(x, 24) if len(p)]
    with ThreadPoolExecutor(6) as havuz:
        z = np.concatenate(list(havuz.map(lambda p: _tflite_calistir(model, p), parcalar)))
    z = np.exp(z - z.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True))[:, :226]


def tahminleri_yaz(ad, olasilik):
    """olasilik: girdi dizisi -> [N, 226]. Etiketler (y, ad) dışındaki bütün girdilere uygulanır."""
    girdi = dict(np.load(GIRDI))
    sonuc = {k: olasilik(x) for k, x in girdi.items() if k not in ("y", "ad")}
    (CIKTI / f"son_P_{ad}.pkl").write_bytes(pickle.dumps(sonuc))
    print("tahmin bitti:", ad, flush=True)


# --- hazırlık -----------------------------------------------------------------------------------------------------


def _girdileri_kur(is_):
    """Döner: model girdileri ve her akışın hangi girdileri kullandığı."""
    import akis
    import cozucu

    tur, akislar = is_
    if tur in ("coz", "ek"):
        return cozucu.hazirla(akislar, cozucu.UYGULAMA if tur == "coz" else cozucu.EK_KESIM)
    girdiler, bilgi = [], []
    for _, kareler, zaman in akislar:
        akisin = []
        for bas, son in akis.ayir(kareler, zaman, en_az=12 if tur == "eski" else 8):
            v, t = kareler[bas:son], zaman[bas:son]
            if tur == "eski":
                akisin.append(len(girdiler))
                girdiler.append(akis.girdi(v))
            else:  # kelime: bölüm içindeki işaretler çözücüyle ayrılır
                dilim, parca, bos = cozucu.parcalar(v, t, cozucu.UYGULAMA)
                akisin.append((dilim, parca, bos, len(girdiler)))
                girdiler += [akis.girdi(v[a:b]) for _, _, a, b, _ in parca]
        bilgi.append(akisin)
    return np.stack(girdiler), bilgi


def hazirla(kume):
    import akis_uret

    # V: kalıba uyan cümleler, D: kalıp dışı diziler
    akislar = {"V": akis_uret.akislar(kume), "D": akis_uret.akislar(kume, disi=True)}
    isler = [(tur, g, k) for k in akislar["V"] for g in "VD" for tur in TUR]
    isler += [("kelime", "D", k) for k in akislar["V"]]
    with ProcessPoolExecutor(3) as havuz:
        sonuc = list(havuz.map(_girdileri_kur, [(tur, akislar[g][k]) for tur, g, k in isler]))
    adlar = ["_".join(i) for i in isler]
    tek = np.load(KOK / f"data/onbellek/{kume}.npz")
    sozluk = np.load(KOK / "data/onbellek/sozluk.npz")
    bilinmeyen = (sozluk["y"] >= 226) & (sozluk["y"] % 2 == 1)  # bu kelimeler eğitimde kullanılmadı
    girdi = {ad: x for ad, (x, _) in zip(adlar, sonuc)}
    girdi.update({k: tek[k] for k in ("sabit", "ayna", "karma", "y", "ad")}, oov=sozluk["sabit"][bilinmeyen])
    np.savez(GIRDI, **girdi)
    BILGI.write_bytes(pickle.dumps((akislar, {ad: b for ad, (_, b) in zip(adlar, sonuc)})))
    print({k: len(v) for k, v in girdi.items()})


# --- ölçüm --------------------------------------------------------------------------------------------------------


def _yuzde(x, basamak=1):
    return round(100 * float(np.mean(x)), basamak)


def tek_isaret_olc(p, y):
    guven, dogru = p["sabit"].max(1), p["sabit"].argmax(1) == y
    s = {k: _yuzde(p[k].argmax(1) == y, 2) for k in ("sabit", "ayna", "karma")}
    s["kabul_.6"] = _yuzde(guven >= 0.6)
    s["kabulde_dogru"] = _yuzde(dogru[guven >= 0.6])
    s["bilinmeyeni_kelime_sanma"] = _yuzde(p["oov"].max(1) >= 0.6)
    return s


def iki_asamali_coz(akislar, bilgi, p, ad, esik):
    """Uygulamadaki gibi: önce az kesim, eşik geçilmezse ek kesimlerle bir daha; puanı yüksek olan alınır."""
    import cozucu

    dogru1, puan1 = cozucu.olc(akislar, bilgi[f"coz_{ad}"], p[f"coz_{ad}"], cozucu.UYGULAMA)
    dogru2, puan2 = cozucu.olc(akislar, bilgi[f"ek_{ad}"], p[f"ek_{ad}"], cozucu.EK_KESIM)
    ilk = (puan1 >= esik) | (puan1 >= puan2)
    return np.where(ilk, dogru1, dogru2), np.where(ilk, puan1, puan2)


def akis_olc(kosul, akislar, bilgi, p, esik):
    import akis
    import cozucu
    from kelime_akis import en_iyi_yol

    kalip, disi = akislar["V"][kosul], akislar["D"][kosul]

    def eski_kural(grup):
        """Her akış için bölümlerin olasılıkları."""
        ad = f"eski_{grup}_{kosul}"
        return [p[ad][sira] if sira else np.zeros((0, 226)) for sira in bilgi[ad]]

    eski, eski_disi = eski_kural("V"), eski_kural("D")
    bulunan = [akis.coz(x) for x in eski]
    eski_dogru = [b is not None and akis.CUMLE[b] == akis.CUMLE[tuple(a[0])] for b, a in zip(bulunan, kalip)]

    dogru, puan = iki_asamali_coz(kalip, bilgi, p, f"V_{kosul}", esik)
    _, disi_puan = iki_asamali_coz(disi, bilgi, p, f"D_{kosul}", esik)

    ad = f"kelime_D_{kosul}"
    kelimeler = []
    for bolumler in bilgi[ad]:
        dizi = []
        for dilim, parca, bos, ilk in bolumler:
            dizi += en_iyi_yol(dilim, parca, bos, np.log(p[ad][ilk : ilk + len(parca)] + 1e-4), cozucu.UYGULAMA)
        kelimeler.append(dizi)

    gercek = [list(a[0]) for a in disi]
    return {
        "eski_cumle": _yuzde(eski_dogru),
        "eski_yanlis": _yuzde([b is not None and not d for b, d in zip(bulunan, eski_dogru)]),
        "eski_uydurma": _yuzde([akis.coz(x) is not None for x in eski_disi]),
        "yeni_cumle": _yuzde(dogru & (puan >= esik)),
        "yeni_yanlis": _yuzde(~dogru & (puan >= esik)),
        "yeni_uydurma": _yuzde(disi_puan >= esik),
        "eski_kelime": _yuzde([g == [int(k) for k in x.argmax(1)] for g, x in zip(gercek, eski_disi)]),
        "yeni_kelime": _yuzde([g == k for g, k in zip(gercek, kelimeler)]),
    }


def rapor_yaz(sonuclar, kosullar):
    """SONUC.md: ilk satırlar uygulamadaki model (referans.json), sonra ölçülenler."""
    referans = KOK / "ml/cumle/referans.json"
    tablo = json.loads(referans.read_text(encoding="utf-8")) if referans.exists() else {}
    tablo.update(sonuclar)

    def satir(*hucreler):
        return "| " + " | ".join(map(str, hucreler)) + " |"

    def cizgi(n):
        return "|---" * n + "|"

    metin = [
        "# Test sonucu (%)",
        "",
        "AUTSL test, eğitimde olmayan 6 kişi. Cümleler test kliplerinin birleştirilmesiyle kuruldu, "
        "gerçek kesintisiz işaretleme değildir.",
        "",
        satir("model", *TEK_ISARET.values()),
        cizgi(len(TEK_ISARET) + 1),
        *[satir(ad, *[s[k] for k in TEK_ISARET]) for ad, s in tablo.items()],
        "",
        satir("model", "akış", *CUMLE_SUTUNLARI.values()),
        cizgi(len(CUMLE_SUTUNLARI) + 2),
        *[satir(ad, k, *[s[k][c] for c in CUMLE_SUTUNLARI]) for ad, s in tablo.items() for k in kosullar],
    ]
    (KOK / "SONUC.md").write_text("\n".join(metin) + "\n", encoding="utf-8")
    print("SONUC.md yazildi")


def olc(esik, adlar):
    akislar, bilgi = pickle.loads(BILGI.read_bytes())
    y = np.load(GIRDI)["y"]
    sonuclar = {}
    for ad in adlar:
        p = pickle.loads((CIKTI / f"son_P_{ad}.pkl").read_bytes())
        tek = tek_isaret_olc(p, y)
        cumle = {k: akis_olc(k, akislar, bilgi, p, esik) for k in akislar["V"]}
        sonuclar[ad] = {**tek, **cumle}
        print("==", ad, tek)
        for k, s in cumle.items():
            print(f"   {k:13}", s)
    (KOK / "SONUC.json").write_text(json.dumps(sonuclar, indent=1))
    rapor_yaz(sonuclar, akislar["V"])


def main():
    CIKTI.mkdir(exist_ok=True)
    adim, ek = sys.argv[1], sys.argv[2:]
    if adim == "hazirla":
        hazirla(ek[0] if ek else "test")
    elif adim == "torch":
        import egitim

        for ad in ek:
            model = egitim.yukle_model(ad)
            tahminleri_yaz(ad, lambda x: egitim.tahmin_tam(model, x).astype(float))
    elif adim == "tahmin":
        for a in ek:
            ad, yol = a.split("=", 1)
            model = Path(yol).read_bytes()
            tahminleri_yaz(ad, lambda x: tflite_olasilik(model, x))
    elif adim == "olc":
        olc(float(ek[1]), ek[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
