"""Cumle modu kaliplari: kaliplar.json'daki bosluklu kaliplari acar ve denetler.

python ml/kaliplar.py            denetle, ozet yaz
python ml/kaliplar.py --liste    uretilen butun cumleleri yaz
"""

import csv
import itertools
import json
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent

# Birlikte kararlastirilan 42 cumle: kaliplar degisince bunlar bozulmamali.
BEKLENEN = """
yardim=Yardım edin!|gecmis_olsun=Geçmiş olsun.|afiyet_olsun=Afiyet olsun.|hoscakal=Hoşça kal.|selam=Selam!
telefon nerede=Telefon nerede?|ogretmen nerede=Öğretmen nerede?|tuvalet nerede=Tuvalet nerede?
anahtar nerede=Anahtar nerede?|eczane nerede=Eczane nerede?|polis nerede=Polis nerede?|ilac nerede=İlaç nerede?
ben hasta hastane nerede=Hastayım, hastane nerede?|ben hasta doktor nerede=Hastayım, doktor nerede?
ben acikmak=Acıktım.|ben cay icmek=Çay içiyorum.|ben calismak=Çalışıyorum.|ben beklemek=Bekliyorum.
ben ozur_dilemek=Özür dilerim.|ben yorgun=Yorgunum.|ben sen sevmek=Seni seviyorum.
ben yemek_pisirmek=Yemek pişiriyorum.
sen nasil=Nasılsın?|sen kim=Sen kimsin?|tamam tesekkur=Tamam, teşekkürler.
ben iyi tesekkur=İyiyim, teşekkür ederim.|hayir tesekkur=Hayır, teşekkürler.
dede hastane var=Dedem hastanede.|bebek aglamak=Bebek ağlıyor.|baba ev yok=Babam evde yok.
kardes okul var=Kardeşim okulda.|anne hasta=Annem hasta.|cocuk hasta=Çocuk hasta.|abla ev var=Ablam evde.
misafir var=Misafir var.|para yok=Param yok.|hastane uzak=Hastane uzak.|ev uzak=Ev uzak.
yarin tatil=Yarın tatil.|yarin okul var=Yarın okul var.|yarin okul yok=Yarın okul yok.|hastane yakin=Hastane yakın.
"""
CIKARILAN = ["ben sut icmek", "ben kitap yok", "okul yakin"]


def ac(veri):
    """Kaliplari acar: [(isaretler, cumle, kalip sirasi)]."""
    kumeler, sonuc = veri["kumeler"], []
    for no, k in enumerate(veri["kaliplar"]):
        parcalar = k["isaret"].split()
        secenekler = [list(kumeler[p[1:-1]]) if p[0] == "[" else [p] for p in parcalar]
        for secim in itertools.product(*secenekler):
            if " ".join(secim) in k.get("haric", []):
                continue
            dolu = {p[1:-1]: s for p, s in zip(parcalar, secim) if p[0] == "["}

            def doldur(cikti):
                return re.sub(r"\{(\w+)\.(\w+)\}", lambda m: kumeler[m[1]][dolu[m[1]]][m[2]], cikti)

            sonuc.append((secim, doldur(k["cikti"]), no))
            if k.get("ben_eki"):
                sonuc.append((("ben",) + secim, doldur(k["cikti"].replace("{KISI.ad}", "{KISI.benli}")), no))
    return sonuc


def denetle(veri):
    """(cumleler, hatalar)"""
    with open(KOK / "docs/SignList_ClassId_TR_EN.csv", encoding="utf-8-sig") as f:
        siniflar = {r["TR"] for r in csv.DictReader(f)}
    cumleler, hatalar, sozluk = ac(veri), [], {}
    for isaretler, cumle, _ in cumleler:
        hatalar += [f"sinif listesinde yok: {w}" for w in isaretler if w not in siniflar]
        if isaretler in sozluk:
            hatalar.append(f"iki anlamli: {' '.join(isaretler)} = {sozluk[isaretler]} / {cumle}")
        sozluk[isaretler] = cumle
    beklenen = [x.split("=") for x in re.split(r"[|\n]", BEKLENEN.strip())]
    if len(beklenen) != 42:
        hatalar.append(f"beklenen cumle sayisi 42 degil: {len(beklenen)}")
    for isaret, cumle in beklenen:
        if sozluk.get(tuple(isaret.split())) != cumle:
            hatalar.append(f"beklenen: {isaret} = {cumle}, cikan: {sozluk.get(tuple(isaret.split()))}")
    hatalar += [f"cikarilmisti: {x}" for x in CIKARILAN if tuple(x.split()) in sozluk]
    return cumleler, hatalar


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    veri = json.loads((KOK / "ml/kaliplar.json").read_text(encoding="utf-8"))
    cumleler, hatalar = denetle(veri)
    if "--liste" in sys.argv:
        for isaretler, cumle, _ in cumleler:
            print(f"{' '.join(isaretler).upper():40} {cumle}")
    diziler = {i for i, _, _ in cumleler}
    onek = {i for i in diziler if any(len(j) > len(i) and j[: len(i)] == i for j in diziler)}
    print(
        f"{len(veri['kaliplar'])} kalip, {len({c for _, c, _ in cumleler})} farkli cumle, {len(diziler)} isaret dizisi, "
        f"{len({w for i in diziler for w in i})} kelime; {len(onek)} dizi daha uzun bir cumlenin basi"
    )
    print("\n".join(hatalar) or "hata yok")
    sys.exit(bool(hatalar))
