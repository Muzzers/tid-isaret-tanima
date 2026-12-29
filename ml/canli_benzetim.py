"""Canlı kullanım benzetimi: AUTSL test kayıtlarına telefonda karşılaşılan zorluklar eklenir, doğruluk ölçülür.

Bu bir gönüllü testi DEĞİLDİR: kayıtlar gerçek, eklenen zorluklar yapaydır. Koşullar ve değerleri ölçümden önce
belirlendi. Aynı kayda bütün modellerde aynı zorluk eklenir.

python ml/canli_benzetim.py uygulama=app/android/app/src/main/assets/sign_model.tflite [ad=yol.tflite ...]
    --kume test|val    --cikti experiments/canli_benzetim.json
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "ml"), str(KOK / "ml/cumle")]
import akis  # noqa: E402
from features import isaret_araligi  # noqa: E402

ISLEM = 4
KAYNAK_FPS = 30
FPS = 10  # telefonda ölçülen hız 9-11

# bölüm, koşul, ayarlar. "bekle": ellerin omuzlardan kaç omuz genişliği aşağıda durduğu
KOSULLAR = [
    ("Kare hızı", "30 FPS (kayıtların kendisi)", {"fps": 30}),
    ("Kare hızı", "15 FPS", {"fps": 15}),
    ("Kare hızı", "10 FPS (telefondaki hız)", {}),
    ("Kare hızı", "6 FPS", {"fps": 6}),
    ("İşaretten önce ve sonra 1-3 sn bekleme", "eller yanda", {"bekle": 1.35}),
    ("İşaretten önce ve sonra 1-3 sn bekleme", "eller kucakta", {"bekle": 1.10}),
    ("İşaretten önce ve sonra 1-3 sn bekleme", "eller masada", {"bekle": 0.95}),
    ("İşaretten önce ve sonra 1-3 sn bekleme", "eller yüksek masada", {"bekle": 0.80}),
    ("Kameraya yakınlık (el kadrajdan çıkıyor)", "göbek hizasının altı görünmüyor", {"alt_sinir": 1.2}),
    ("Kameraya yakınlık (el kadrajdan çıkıyor)", "göğüs altı görünmüyor", {"alt_sinir": 0.9}),
    ("Kameraya yakınlık (el kadrajdan çıkıyor)", "yalnızca omuz çevresi görünüyor", {"alt_sinir": 0.6}),
    ("Elin bulunamadığı kareler", "%10", {"kayip": 0.10}),
    ("Elin bulunamadığı kareler", "%25", {"kayip": 0.25}),
    ("Elin bulunamadığı kareler", "%40", {"kayip": 0.40}),
    ("Nokta titremesi (omuz genişliğine göre)", "%2", {"titreme": 0.02}),
    ("Nokta titremesi (omuz genişliğine göre)", "%5", {"titreme": 0.05}),
    ("Kaydın kesilmesi", "ilk %20 eksik", {"bas_kes": 0.2}),
    ("Kaydın kesilmesi", "son %20 eksik", {"son_kes": 0.2}),
    ("Hepsi birlikte", "masada bekleme, %10 kayıp, %2 titreme", {"bekle": 0.95, "kayip": 0.10, "titreme": 0.02}),
]


def bekleme_kareleri(dolu, n, yukseklik, rng):
    """`dolu` karesindeki eller gövdenin iki yanında, verilen yükseklikte hareketsiz durur."""
    kareler = np.repeat(dolu[None], n, 0).astype(np.float32)
    for bayrak, bas, bilek, yan in ((98, 0, 94, 0.35), (99, 42, 96, -0.35)):
        if dolu[bayrak] < 0.5:
            continue
        el = dolu[bas : bas + 42].reshape(21, 2)
        yan = yan if dolu[86] > 0 else -yan
        kareler[:, bas : bas + 42] = (el - el[0] + [yan, yukseklik]).reshape(42)
        kareler[:, bilek : bilek + 2] = [yan, yukseklik]
    kareler[:, :98] += rng.normal(0, 0.008, (n, 98))
    return kareler


def uygula(kareler, rng, fps=FPS, bekle=None, alt_sinir=None, kayip=0, titreme=0, bas_kes=0, son_kes=0):
    v = kareler[:: KAYNAK_FPS // fps].copy()
    n = len(v)
    v = v[int(n * bas_kes) : n - int(n * son_kes)]
    if bekle is not None:
        dolu = v[np.argmax(v[:, 98:].sum(1))]
        once, sonra = (bekleme_kareleri(dolu, int(rng.integers(fps, 3 * fps + 1)), bekle, rng) for _ in range(2))
        v = np.concatenate([once, v, sonra])
    if titreme:
        v[:, :98] += rng.normal(0, titreme, (len(v), 98))
    if alt_sinir is not None:
        v[:, 98:] *= v[:, [1, 43]] < alt_sinir
    if kayip:
        v[:, 98:] *= rng.random((len(v), 2)) >= kayip
    akis.gorunmeyen_eli_sil(v)
    return v


def kes(v):
    """Uygulamadaki bekleme kesme kuralı (SignClassifier.beklemeyiKes)."""
    bilek = np.stack([v[:, 0:2], v[:, 42:44]], 1)
    bas, son = isaret_araligi(bilek, v[:, 98:] > 0.5)
    return v[bas:son]


_yorumlayici = {}


def tahmin(yol, girdiler):
    if yol not in _yorumlayici:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
        _yorumlayici[yol] = Interpreter(yol, num_threads=1)
        _yorumlayici[yol].allocate_tensors()
    y = _yorumlayici[yol]
    giris, cikis = y.get_input_details()[0]["index"], y.get_output_details()[0]["index"]
    sonuc = []
    for x in girdiler:
        y.set_tensor(giris, x[None])
        y.invoke()
        sonuc.append(y.get_tensor(cikis)[0][:226].argsort()[::-1][:5])
    return np.array(sonuc)


def _parca(is_):
    kume, no, kosul_no, modeller, atla = is_
    veri = akis.Veri(kume)
    secilen = np.arange(no, len(veri.y), ISLEM * atla)
    ayar = KOSULLAR[kosul_no][2]
    ham = [uygula(veri.klip(i), np.random.default_rng([2026, kosul_no, i]), **ayar) for i in secilen]
    girdiler = {"kesmesiz": [akis.girdi(v) for v in ham], "kesmeli": [akis.girdi(kes(v)) for v in ham]}
    y = veri.y[secilen][:, None]
    return {(ad, k): tahmin(yol, x) == y for ad, yol in modeller for k, x in girdiler.items()}


def guven_araligi(p, n, z=1.96):
    """Wilson aralığı (%95), yüzde."""
    orta, yari = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * float((orta + i * yari) / (1 + z * z / n)), 1) for i in (-1, 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modeller", nargs="+", metavar="ad=yol")
    ap.add_argument("--kume", default="test", choices=["test", "val"])
    ap.add_argument("--atla", type=int, default=1, help="her n kayıttan biri (hızlı deneme)")
    ap.add_argument("--cikti")
    a = ap.parse_args()
    modeller = [tuple(m.split("=", 1)) for m in a.modeller]

    sonuc = []
    with ProcessPoolExecutor(ISLEM) as havuz:
        for no, (bolum, ad, _) in enumerate(KOSULLAR):
            parcalar = list(havuz.map(_parca, [(a.kume, p, no, modeller, a.atla) for p in range(ISLEM)]))
            satir = {"bolum": bolum, "kosul": ad}
            for m, _ in modeller:
                for k in ("kesmesiz", "kesmeli"):
                    dogru = np.concatenate([p[m, k] for p in parcalar])
                    ilk1, n = float(dogru[:, 0].mean()), len(dogru)
                    satir[f"{m}/{k}"] = {
                        "ilk1": round(100 * ilk1, 2),
                        "ilk5": round(100 * float(dogru.any(1).mean()), 2),
                        "aralik": guven_araligi(ilk1, n),
                        "n": n,
                    }
            sonuc.append(satir)
            print(
                f"{bolum[:28]:28} {ad[:40]:40}",
                *(f"{v['ilk1']:6.2f}" for v in satir.values() if isinstance(v, dict)),
                flush=True,
            )
    if a.cikti:
        Path(a.cikti).write_text(
            json.dumps({"kume": a.kume, "sonuc": sonuc}, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
