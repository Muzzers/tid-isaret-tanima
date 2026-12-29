"""Kelime sayfalarindan ornek cumlelerin transkripsiyon ve cevirisini cikarir.

Once fetch_tid_sozluk.py calistirilmali. Sayfalar --cache'te saklanir, yarida
kesilirse ayni komut kaldigi yerden devam eder.

    python ml/fetch_tid_sozluk_examples.py [--limit N]
"""
import argparse
import csv
import html
import re
from pathlib import Path

from download_tid_sozluk_videos import request

BASE = "https://tidsozluk.aile.gov.tr"
FIELDS = ["id", "tr", "anlam_no", "tur", "anlam", "transkripsiyon", "ceviri", "video"]


def clean(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def field(block, title):
    m = re.search(title + r":\s*</div>\s*<div[^>]*>(.*?)</div>", block, re.S)
    return clean(m[1]) if m else ""


def parse(text, word_id, tr):
    for meaning in re.split(r'<div class="container-fluid brdr inZero anlam"', text)[1:]:
        code = re.search(r'data-code="([^"]*)"', meaning)
        kinds = re.findall(r'badge_tur">(.*?)</span>', meaning, re.S)
        gloss = re.search(r'<span style="margin-left:10px;">(.*?)</span>', meaning, re.S)
        for block in meaning.split('<div class="row inZero ornek"')[1:]:
            video = re.search(r'data-target="([^"]*/ornek/[^"]*_cr_0\.5\.mp4)"', block)
            yield {
                "id": word_id, "tr": tr,
                "anlam_no": code[1] if code else "",
                "tur": ", ".join(clean(k) for k in kinds),
                "anlam": clean(gloss[1]) if gloss else "",
                "transkripsiyon": field(block, "TRANSKRİPSİYON"),
                "ceviri": field(block, "Çeviri"),
                "video": BASE + html.unescape(video[1]) if video else "",
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("docs/tid_sozluk_kelimeler.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tid_sozluk_html/kelime"))
    ap.add_argument("--out", type=Path, default=Path("docs/tid_sozluk_ornekler.csv"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)

    with a.csv.open(encoding="utf-8-sig", newline="") as fh:
        words = list(csv.DictReader(fh))[: a.limit]
    rows = []
    for i, w in enumerate(words, 1):
        f = a.cache / f"{w['id']}.html"
        if f.exists():
            text = f.read_text(encoding="utf-8")
        else:
            res = request(w["url"])
            text = res[0].decode("utf-8") if res else ""
            if f"/vidz_proc/{w['id']}/" not in text:
                print("UYARI beklenmeyen sayfa:", w["url"], flush=True)
                continue
            f.write_text(text, encoding="utf-8")
        found = list(parse(text, w["id"], w["tr"]))
        n = len(set(re.findall(r'/ornek/[^"]*_cr_0\.5\.mp4', text)))
        if len({r["video"] for r in found if r["video"]}) != n:
            print(f"UYARI {w['id']}: sayfada {n} ornek, {len(found)} ayristirildi", flush=True)
        rows += found
        if i % 100 == 0:
            print(f"sayfa {i}/{len(words)}", flush=True)

    with a.out.open("w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(words)} kelime, {len(rows)} ornek cumle -> {a.out}")


if __name__ == "__main__":
    main()
