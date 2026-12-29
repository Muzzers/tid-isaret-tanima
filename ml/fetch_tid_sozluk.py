"""Guncel TID Sozlugu'ndeki (tidsozluk.aile.gov.tr) kelime listesini CSV'ye cikarir.

Yalnizca metin ve video adresleri alinir; videolar indirilmez.
Sayfalar --cache klasorunde saklanir, tekrar kosuda yeniden istenmez.

    python ml/fetch_tid_sozluk.py --cache data/tid_sozluk_html
"""
import argparse
import csv
import html
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://tidsozluk.aile.gov.tr"
LETTERS = "ABCÇDEFGHIİJKLMNOÖPRSŞTUÜVWYZ"  # sitede Q ve X icin sayfa yok
PAGE_SIZE = 10
DELAY = 1.3  # sn; site dakikada ~60 istekten sonra 429 donduruyor


def get(letter, page, cache):
    f = cache / f"{LETTERS.index(letter):02d}_{page:03d}.html"
    if f.exists():
        return f.read_text(encoding="utf-8")
    url = f"{BASE}/tr/Alfabetik/Arama/{urllib.parse.quote(letter)}?p={page}"
    for attempt in range(4):
        time.sleep(DELAY)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                text = r.read().decode("utf-8")
            break
        except OSError as e:
            if attempt == 3:
                raise
            limited = isinstance(e, urllib.error.HTTPError) and e.code == 429
            time.sleep(60 if limited else 2)
    # Sunucu baska sayfa dondururse sessizce eksik veri olusmasin
    got = re.search(r'id="rezults"[^>]*data-page="(\d+)"', text)
    if not got or int(got[1]) != page:
        raise RuntimeError(f"beklenmeyen yanit: {url}")
    f.write_text(text, encoding="utf-8")
    return text


def total(text):
    return int(re.search(r'id="rezults"[^>]*data-total="(\d+)"', text)[1])


def parse(text):
    for block in text.split('<div class="rezult_item row"')[1:]:
        href = html.unescape(re.search(r'<a href="(/tr/[^"]+\?d=\d+)"', block)[1])
        word = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)[1]
        en = re.search(r'rezult_item_en_span">(.*?)</span>', block, re.S)
        videos = re.findall(r'<source src="([^"#]+)', block)
        yield {
            "id": href.rsplit("=", 1)[1],
            "tr": " ".join(html.unescape(word).split()),
            "en": " ".join(html.unescape(en[1]).split()) if en else "",
            "url": BASE + href,
            "videolar": " ".join(BASE + html.unescape(v) for v in videos),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/tid_sozluk_html"))
    ap.add_argument("--out", type=Path, default=Path("docs/tid_sozluk_kelimeler.csv"))
    ap.add_argument("--out-letters", type=Path, default=Path("docs/tid_sozluk_harfler.csv"))
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)

    first = {c: get(c, 1, a.cache) for c in LETTERS}
    jobs = [(c, p) for c in LETTERS
            for p in range(1, math.ceil(total(first[c]) / PAGE_SIZE) + 1)]
    pages = [get(c, p, a.cache) for c, p in jobs]

    words, seen = {}, {c: set() for c in LETTERS}
    for (c, _), text in zip(jobs, pages):
        for row in parse(text):
            words.setdefault(row["id"], {**row, "harfler": ""})
            if c not in words[row["id"]]["harfler"]:
                words[row["id"]]["harfler"] += c
            seen[c].add(row["id"])

    for c in LETTERS:
        if len(seen[c]) != total(first[c]):
            print(f"UYARI {c}: site {total(first[c])} diyor, {len(seen[c])} bulundu")

    rows = sorted(words.values(), key=lambda r: int(r["id"]))
    # utf-8-sig: Excel Turkce karakterleri dogru acsin
    with a.out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "tr", "en", "harfler", "url", "videolar"])
        w.writeheader()
        w.writerows(rows)
    with a.out_letters.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["harf", "kelime_sayisi", "url"])
        for c in LETTERS:
            w.writerow([c, len(seen[c]),
                        f"{BASE}/tr/Alfabetik/Arama/{urllib.parse.quote(c)}"])
    print(f"{len(jobs)} sayfa, {len(rows)} tekil kelime -> {a.out}")


if __name__ == "__main__":
    main()
