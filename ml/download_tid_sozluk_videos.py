"""TID Sozlugu isaret ve ornek cumle videolarini en yuksek cozunurlukte indirir.

Once fetch_tid_sozluk.py (ornek icin fetch_tid_sozluk_examples.py) calistirilmali. Yarida kesilirse ayni komut kaldigi
yerden devam eder. Istekler tek tek ve araliklidir (site ~60 istek/dk sinirli).

    python ml/download_tid_sozluk_videos.py {isaret,ornek} [--limit N]
"""
import argparse
import csv
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

DELAY = 1.2  # sn


def request(url):
    """(govde, icerik turu); adres sitede yoksa None."""
    for attempt in range(5):
        time.sleep(DELAY)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()  # eksik govde IncompleteRead firlatir
                kind = r.headers.get("Content-Type", "")
            return body, kind
        except (OSError, http.client.HTTPException) as e:
            code = getattr(e, "code", None)
            if code == 404:
                return None
            if attempt == 4:
                raise
            time.sleep(60 * (attempt + 1) if code == 429 else 3)


def download(url, dest):
    """Basariliysa bayt sayisini, video sitede yoksa None dondurur."""
    res = request(url)
    if res is None:
        return None
    body, kind = res
    if not kind.startswith("video/") or body[4:8] != b"ftyp":
        raise RuntimeError(f"video degil ({kind}): {url}")
    part = dest.with_suffix(".part")
    part.write_bytes(body)
    part.replace(dest)
    return len(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tur", choices=["isaret", "ornek"])
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/tid_sozluk_videolar"))
    ap.add_argument("--limit", type=int, help="yalnizca ilk N video (deneme)")
    a = ap.parse_args()
    a.csv = a.csv or Path("docs") / (
        "tid_sozluk_kelimeler.csv" if a.tur == "isaret" else "tid_sozluk_ornekler.csv")

    jobs = []
    with a.csv.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            for url in row["videolar" if a.tur == "isaret" else "video"].split():
                # listede kucuk onizleme (0.1) var; ayni videonun buyugu 0.5
                big = url.replace("_cr_0.1.mp4", "_cr_0.5.mp4")
                jobs.append((big, a.out / a.tur / row["id"] / big.rsplit("/", 1)[1]))
    jobs = list(dict.fromkeys(jobs))[: a.limit]

    new = size = 0
    missing = []
    for i, (url, dest) in enumerate(jobs, 1):
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            n = download(url, dest)
            if n is None:
                missing.append(url)
            else:
                new += 1
                size += n
        if i % 100 == 0:
            print(f"{i}/{len(jobs)}", flush=True)
    print(f"toplam {len(jobs)}, yeni {new} ({size / 1e6:.1f} MB), sitede yok {len(missing)}")
    for url in missing:
        print("YOK", url)


if __name__ == "__main__":
    main()
