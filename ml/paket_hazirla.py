"""Egitim paketini kurar: TID_Egitim_Paketi.zip (kod + hazir noktalar + egitilmis model).

    python ml/paket_hazirla.py --veri <data klasoru> --cikti <zip yolu>

--veri klasorunde keypoints/, "archive (1)"/*_labels.csv, keypoints_sozluk/meta.json, sozluk_noktalar/ bulunmali.
Istege bagli: --model (checkpoints/ ve cikti/ iceren klasor), --sozluk (sozluk_noktalar baska yerdeyse), --csv.
"""
import argparse
import json
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
AD = "TID_Egitim_Paketi"
KOD = ["ml/features.py", "ml/saglamlik_testi.py", "ml/models.py", "ml/extract_keypoints.py", "ml/kaliplar.py", "ml/kaliplar.json", "docs/SignList_ClassId_TR_EN.csv"]


def icerik(f):
    b = f.read_bytes()
    if f.name == "meta.json":  # yalnizca gereken alanlar; bu bilgisayarin yollari pakete girmesin
        m = json.loads(b)
        return json.dumps({"isaret": [dict(npz=x["npz"].replace("\\", "/").split("/")[-1], cls=x["cls"]) for x in m["isaret"]]}).encode()
    return b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") if f.suffix == ".bat" else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", type=Path, default=KOK / "data"); ap.add_argument("--sozluk", type=Path)
    ap.add_argument("--csv", type=Path, default=KOK / "docs/tid_sozluk_ornekler.csv")
    ap.add_argument("--model", type=Path); ap.add_argument("--cikti", type=Path, default=KOK / "data/paket" / f"{AD}.zip")
    a = ap.parse_args()
    d = [(f, f.name) for f in sorted((KOK / "ml/paket").glob("*")) if f.is_file()] + [(KOK / k, k) for k in KOD]
    d += [(f, f"ml/cumle/{f.name}") for f in sorted((KOK / "ml/cumle").glob("*")) if f.suffix in (".py", ".json")]
    d += [(a.csv, "docs/tid_sozluk_ornekler.csv"), (a.veri / "keypoints_sozluk/meta.json", "data/keypoints_sozluk/meta.json")]
    for s in ("train", "val", "test"):
        d.append((a.veri / "archive (1)" / f"{s}_labels.csv", f"data/archive (1)/{s}_labels.csv"))
        d += [(f, f"data/keypoints/{s}/{f.name}") for f in sorted((a.veri / "keypoints" / s).glob("*.npz"))]
    d += [(f, f"data/sozluk_noktalar/{f.name}") for f in sorted((a.sozluk or a.veri / "sozluk_noktalar").glob("*.npz"))]
    if a.model:
        d += [(a.model / y, y) for y in ("checkpoints/son2_s0.pt", "cikti/son2_s0_int8.tflite")]
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.cikti, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f, yol in d:
            z.writestr(f"{AD}/{yol}", icerik(f))
    print(a.cikti, len(d), "dosya", f"{a.cikti.stat().st_size / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
