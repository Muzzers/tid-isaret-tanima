"""Çıkarılmış noktaları tek dosyada toplar: data/onbellek/{train,val,test,sozluk}.npz

    python ml/cumle/onbellek.py train val test sozluk

Dosyada x (bütün kareler art arda), boy (video başına kare), y (kelime) ve sabit (64 kareye örneklenmiş hali) bulunur.
Doğrulama ve test için ayna görüntüsü ve bozulmuş hali de eklenir.
"""

import csv
import json
import sys
from pathlib import Path, PureWindowsPath

import numpy as np

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "ml"))
from features import aynala, el_gorunen_kisim, fix_length, normalize, to_vec  # noqa: E402
from saglamlik_testi import boz  # noqa: E402

ONBELLEK = KOK / "data/onbellek"

# Tanımı başka anlama gelen ya da AUTSL'deki işaretten farklı olduğu belli videolar (kelime_anlam)
YANLIS = """0001_01-02 0009_09-02 0013_13-02 0013_13-03 0026_26-02 0054_54-02 0072_72-02 0096_96-03 0098_98-02
0144_144-02 0182_182-03 0034_34-03 0255_255-03 0289_289-03 0332_332-02 0352_352-03 0457_457-02 0509_509-02 0578_578-02
0609_609-02 0630_630-02 0657_657-02 0782_782-02 0808_808-02 0818_818-01 0818_818-02 0818_818-03 0869_869-02
0909_909-02 0909_909-03 0942_942-01 0953_953-02 1264_1264-01 1343_1343-02 1553_1553-02 1553_1553-03
1556_1556-01 1556_1556-02 1646_1646-02 1834_1834-01 1834_1834-02""".split()
# Tanımı yazmayan videolardan yalnızca önceki modelin ilk 5 tahmininde doğru kelimeyi gördükleri kullanılır
TANIMSIZ_IYI = """0040_40-01 0054_54-03 0147_147-03 0174_174-01 0257_257-01 0405_405-02 0443_443-03 0471_471-02
0514_514-02 0566_566-02 0647_647-02 0662_662-01 0688_688-03 0731_731-01 0771_771-03 0821_821-01 0821_821-02 0825_825-02
0842_842-02 0856_856-02 0869_869-01 0877_877-02 0993_993-03 1239_1239-02 1239_1239-03 1369_1369-03 1600_1600-01
1684_1684-02 1688_1688-02 1711_1711-02""".split()


def girdi(video):
    return to_vec(*fix_length(*video))


def kaydet(cikti, videolar, **ek):
    boy = np.array([len(eller) for eller, _, _ in videolar])
    x = np.concatenate([to_vec(*v) for v in videolar]).astype(np.float16)
    np.savez(ONBELLEK / f"{cikti}.npz", x=x, boy=boy, sabit=np.stack([girdi(v) for v in videolar]), **ek)
    print(cikti, len(videolar), x.shape, "en uzun", boy.max(), flush=True)


def autsl(bolme):
    videolar, y, adlar = [], [], []
    with open(KOK / f"data/archive (1)/{bolme}_labels.csv") as f:
        for ad, sinif in csv.reader(f):
            dosya = KOK / f"data/keypoints/{bolme}/{ad}.npz"
            if dosya.exists():
                videolar.append(normalize(dict(np.load(dosya))))
                y.append(int(sinif))
                adlar.append(ad)
    ek = {}
    if bolme != "train":
        rng = np.random.default_rng(0)
        ek["ayna"] = np.stack([girdi(aynala(*v)) for v in videolar])
        ek["karma"] = np.stack([girdi(boz("karma", *v, rng)) for v in videolar])
    kaydet(bolme, videolar, y=np.array(y), ad=np.array(adlar), **ek)


def sozluk():
    """TİD Sözlüğü: AUTSL kelimeleri kendi numarasını, diğerleri 226'dan başlayan yeni numaralar alır."""
    with open(KOK / "docs/tid_sozluk_ornekler.csv", encoding="utf-8-sig") as f:
        anlam = {(r["id"], r["anlam_no"]): r["anlam"] for r in csv.DictReader(f)}
    with open(KOK / "data/keypoints_sozluk/meta.json", encoding="utf-8") as f:
        eslesen = {PureWindowsPath(m["npz"]).stem: m["cls"][0] for m in json.load(f)["isaret"]}
    eslesen_kelimeler = {ad.split("_")[0] for ad in eslesen}

    videolar, y, adlar, atilan, diger = [], [], [], 0, {}
    for dosya in sorted((KOK / "data/sozluk_noktalar").glob("*.npz")):
        ad = dosya.stem.split("_cr_")[0]
        kelime, anlam_no = ad.split("_")[:2]
        if dosya.stem in eslesen:
            tanimsiz = not anlam.get((kelime, anlam_no))
            if ad in YANLIS or (tanimsiz and ad not in TANIMSIZ_IYI):
                atilan += 1
                continue
            sinif = eslesen[dosya.stem]
        elif kelime in eslesen_kelimeler:
            continue
        else:
            sinif = diger.setdefault(kelime, 226 + len(diger))
        d = dict(np.load(dosya))
        for k in ("hands", "pose"):  # sözlük videoları 3:2, AUTSL kare
            d[k][..., 0] *= 1.5
        d = el_gorunen_kisim(d)
        if d is None:
            atilan += 1
            continue
        videolar.append(normalize(d))
        y.append(sinif)
        adlar.append(ad)
    y = np.array(y)
    bilinen = y < 226
    print(f"AUTSL kelimesi: {bilinen.sum()} video, {len(set(y[bilinen]))} kelime")
    print(f"diger: {(~bilinen).sum()} video, {len(diger)} kelime; atilan {atilan}")
    kaydet("sozluk", videolar, y=y, ad=np.array(adlar))


if __name__ == "__main__":
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    for bolme in sys.argv[1:]:
        sozluk() if bolme == "sozluk" else autsl(bolme)
