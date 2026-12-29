"""Butun noktalari tek dosyaya toplar (data/onbellek/*.npz) ve sozluk videolarini etiketler."""
import csv, json, re, sys
from pathlib import Path, PureWindowsPath
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "ml")]
from features import aynala, el_gorunen_kisim, fix_length, normalize, to_vec
from saglamlik_testi import boz
O = REPO / "data/onbellek"

# Tanimi baska anlama gelen ya da AUTSL'deki isaretle ayni olmadigi belli videolar (kelime_anlam)
YANLIS = """0001_01-02 0009_09-02 0013_13-02 0013_13-03 0026_26-02 0054_54-02 0072_72-02 0096_96-03 0098_98-02
0144_144-02 0182_182-03 0034_34-03 0255_255-03 0289_289-03 0332_332-02 0352_352-03 0457_457-02 0509_509-02 0578_578-02
0609_609-02 0630_630-02 0657_657-02 0782_782-02 0808_808-02 0818_818-01 0818_818-02 0818_818-03 0869_869-02
0909_909-02 0909_909-03 0942_942-01 0953_953-02 1264_1264-01 1343_1343-02 1553_1553-02 1553_1553-03
1556_1556-01 1556_1556-02 1646_1646-02 1834_1834-01 1834_1834-02""".split()
# Tanimi yazmayan ama mevcut modelin ilk 5'te dogru kelimeyi gordugu videolar kullanilir, gerisi atilir
TANIMSIZ_IYI = """0040_40-01 0054_54-03 0147_147-03 0174_174-01 0257_257-01 0405_405-02 0443_443-03 0471_471-02
0514_514-02 0566_566-02 0647_647-02 0662_662-01 0688_688-03 0731_731-01 0771_771-03 0821_821-01 0821_821-02 0825_825-02
0842_842-02 0856_856-02 0869_869-01 0877_877-02 0993_993-03 1239_1239-02 1239_1239-03 1369_1369-03 1600_1600-01
1684_1684-02 1688_1688-02 1711_1711-02""".split()


def kaydet(cikti, ham, **ek):
    boy = np.array([len(h) for h, _, _ in ham])
    x = np.concatenate([to_vec(*h) for h in ham]).astype(np.float16)
    np.savez(O / f"{cikti}.npz", x=x, boy=boy, sabit=np.stack([to_vec(*fix_length(*h)) for h in ham]), **ek)
    print(cikti, len(ham), x.shape, "en uzun", boy.max(), flush=True)


def autsl(s):
    ham, y, ad = [], [], []
    for n, c in csv.reader(open(REPO / f"data/archive (1)/{s}_labels.csv")):
        f = REPO / f"data/keypoints/{s}/{n}.npz"
        if f.exists():
            ham.append(normalize(dict(np.load(f)))); y.append(int(c)); ad.append(n)
    ek = {}
    if s != "train":
        rng = np.random.default_rng(0)
        ek = dict(ayna=np.stack([to_vec(*fix_length(*aynala(*h))) for h in ham]),
                  karma=np.stack([to_vec(*fix_length(*boz("karma", *h, rng))) for h in ham]))
    kaydet(s, ham, y=np.array(y), ad=np.array(ad), **ek)


def sozluk():
    anlam = {(r["id"], r["anlam_no"]): r["anlam"] for r in csv.DictReader(open(REPO / "docs/tid_sozluk_ornekler.csv", encoding="utf-8-sig"))}
    cls = {PureWindowsPath(m["npz"]).stem: m["cls"][0]
           for m in json.load(open(REPO / "data/keypoints_sozluk/meta.json", encoding="utf-8"))["isaret"]}
    ham, y, ad, atilan = [], [], [], []
    diger = {}
    for f in sorted((REPO / "data/sozluk_noktalar").glob("*.npz")):
        k = f.stem.split("_cr_")[0]; kid = k.split("_")[0]
        if f.stem in cls:
            if k in YANLIS or (not anlam.get((kid, k.split("_")[1])) and k not in TANIMSIZ_IYI):
                atilan.append(k); continue
            c = cls[f.stem]
        elif kid in {n.split("_")[0] for n in cls}:
            continue
        else:
            c = diger.setdefault(kid, 226 + len(diger))
        d = dict(np.load(f)); d["hands"][..., 0] *= 1.5; d["pose"][..., 0] *= 1.5
        d = el_gorunen_kisim(d)
        if d is None:
            atilan.append(k); continue
        ham.append(normalize(d)); y.append(c); ad.append(k)
    y = np.array(y)
    print("AUTSL kelimesi:", (y < 226).sum(), "video,", len(set(y[y < 226])), "kelime | diger:", (y >= 226).sum(), "video,", len(diger), "kelime | atilan", len(atilan))
    kaydet("sozluk", ham, y=y, ad=np.array(ad))


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    for i in sys.argv[1:]:
        sozluk() if i == "sozluk" else autsl(i)
