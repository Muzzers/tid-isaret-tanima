"""Yeni modelin butun adimlari. Her adim biten isi atlar; yarida kalirsa ayni komut yeniden calistirilir.

python ml/cumle/calistir.py kontrol    ekran karti ve veri dosyalari yerinde mi
python ml/cumle/calistir.py veri       data/keypoints -> data/onbellek (yaklasik 3 GB)
python ml/cumle/calistir.py egit       uygulamadaki modelin tarifi, 3 tohum (--hizli: 1 epoch deneme)
python ml/cumle/calistir.py test       egitilenleri test eder: SONUC.md
python ml/cumle/calistir.py paketle    SONUCLAR.zip
"""

import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path

K = Path(__file__).resolve().parents[2]
B = K / "ml" / "cumle"
# Uygulamadaki modelin (son2_s0) ayarlari + --canli (masada bekleyen eller, kadrajdan cikan el).
# val egitime dahildir: val yuzdeleri basari olcusu DEGILDIR, yalnizca test kullanilir.
TARIF = (
    "--ek --d 384 --katman 4 --lr 5e-4 --mixup 0.2 --epochs 45 --sozluk tam --sozluk_kat 8 "
    "--red 2 --akis_n 40000 --oov yari --val_dahil --canli"
).split()
ONBELLEK = [
    ("onbellek.py", ["train", "val", "test", "sozluk"], ["train", "val", "test", "sozluk"]),
    ("parca_veri.py", [], ["akis_train", "akis_val"]),
    ("cozucu_veri.py", [], ["akis2_train", "akis2_val"]),
]


def kos(betik, *ek, log=None):
    p = subprocess.Popen(
        [sys.executable, "-u", str(B / betik), *ek],
        cwd=K,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    d = open(K / "loglar" / f"{log}.log", "w", encoding="utf-8") if log else None
    for s in p.stdout:
        print(s, end="", flush=True)
        if d:
            d.write(s)
            d.flush()
    if d:
        d.close()
    return p.wait()


def kontrol():
    import torch

    hata = []
    if torch.cuda.is_available():
        x = torch.randn(2000, 2000, device="cuda")
        (x @ x).sum().item()
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"ekran karti: {torch.cuda.get_device_name(0)}, {gb:.1f} GB")
        if gb < 3.5:
            hata.append("ekran karti bellegi 4 GB'den az, egitim sigmaz")
    elif torch.backends.mps.is_available():
        print("ekran karti: Apple (MPS). Egitim calisir; sureler NVIDIA icin yazildi, burada farkli olabilir")
    else:
        hata.append("ekran karti gorunmuyor. NVIDIA varsa surucuyu guncelleyin (nvidia.com/drivers)")
    for d, n in {
        "keypoints/train": 28132,
        "keypoints/val": 4418,
        "keypoints/test": 3741,
        "sozluk_noktalar": 3400,
    }.items():
        v = sum(1 for _ in (K / "data" / d).glob("*.npz"))
        print(f"data/{d}: {v} dosya")
        if v != n:
            hata.append(f"data/{d}: {n} dosya olmaliydi, {v} var. Zip'i yeniden cikarin")
    for d in [f"data/archive (1)/{s}_labels.csv" for s in ("train", "val", "test")] + [
        "data/keypoints_sozluk/meta.json",
        "docs/tid_sozluk_ornekler.csv",
    ]:
        if not (K / d).exists():
            hata.append(f"{d} yok")
    print("\n" + ("\n".join("HATA: " + h for h in hata) or "HER SEY HAZIR"))
    return bool(hata)


def veri():
    import numpy as np

    for betik, ek, cikan in ONBELLEK:
        bozuk = []
        for c in cikan:  # yarim yazilmis dosya "bitti" sayilmasin
            try:
                np.load(K / "data/onbellek" / f"{c}.npz")["y"]
            except Exception:
                bozuk.append(c)
        if not bozuk:
            print(betik, "zaten bitmis, atlandi")
        elif kos(betik, *(bozuk if ek else [])):
            sys.exit(f"HATA: {betik} yarida kaldi")
    print("VERI HAZIR")


def egit(tohumlar, hizli):
    for d in ("checkpoints", "loglar"):
        (K / d).mkdir(exist_ok=True)
    for ad, ek in ([("deneme", ["--epochs", "1"])] if hizli else [(f"canli_s{s}", ["--seed", s]) for s in tohumlar]):
        if not hizli and (K / "checkpoints" / f"{ad}.pt").exists():
            print(ad, "zaten bitmis, atlandi")
            continue
        for deneme in (1, 2):  # 4 GB kartta baska program bellek alirsa bir kez daha denenir
            print(f"=== {ad} basladi {time.strftime('%H:%M')} ===", flush=True)
            if not kos("egitim.py", "--ad", ad, *TARIF, *ek, log=ad):
                break
            if deneme == 2:
                sys.exit(f"HATA: {ad} yarida kaldi. loglar/{ad}.log dosyasina bakin")
    print("EGITIM BITTI")


def test(adlar):
    adlar = adlar or sorted(p.stem for p in (K / "checkpoints").glob("canli_s*.pt"))
    if not adlar:
        sys.exit("HATA: checkpoints/ altinda canli_s*.pt yok, once egitim")
    bilgi, kalip = K / "cikti/son_bilgi.pkl", K / "ml/kaliplar.json"
    eski = not bilgi.exists() or bilgi.stat().st_mtime < kalip.stat().st_mtime  # cumle listesi degistiyse yeniden
    if eski and kos("son_test.py", "hazirla", "test"):
        sys.exit("HATA: test verisi hazirlanamadi")
    if kos("son_test.py", "torch", *adlar) or kos("son_test.py", "olc", "test", "-2.8", *adlar):
        sys.exit("HATA: test yarida kaldi")


def paketle():
    f = [
        x
        for d in ("SONUC.md", "SONUC.json", "checkpoints/canli_s*.pt", "loglar/*", "cikti/*_int8.tflite")
        for x in sorted(K.glob(d))
    ]
    if not (K / "SONUC.md").exists() or not any(x.suffix == ".pt" for x in f):
        sys.exit("HATA: once egitim ve test bitmeli")
    with zipfile.ZipFile(K / "SONUCLAR.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for x in f:
            z.write(x, x.relative_to(K))
    print("SONUCLAR.zip hazir")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("is_", choices=["kontrol", "veri", "egit", "test", "paketle"])
    ap.add_argument("adlar", nargs="*")
    ap.add_argument("--tohumlar", default="0,1,2")
    ap.add_argument("--hizli", action="store_true")
    a = ap.parse_args()
    sys.exit(
        {
            "kontrol": kontrol,
            "veri": veri,
            "egit": lambda: egit(a.tohumlar.split(","), a.hizli),
            "test": lambda: test(a.adlar),
            "paketle": paketle,
        }[a.is_]()
    )
