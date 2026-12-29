"""Canli akis benzetimi: ayni kisinin AUTSL klipleri duraklamalarla uc uca eklenir, telefon kare hizina
indirilir, SegmentTracker.kt + kirp + 64 kare ornekleme aynen uygulanir. Hicbir isaret siniri modele verilmez."""
import csv, json, sys
import numpy as np
from pathlib import Path
K = Path(__file__).resolve().parents[2]; W = K; sys.path.insert(0, str(K / "ml"))
import kaliplar
no = {r["TR"]: int(r["ClassId"]) for r in csv.DictReader(open(W / "docs/SignList_ClassId_TR_EN.csv", encoding="utf-8-sig"))}
_v = json.loads((W / "ml/kaliplar.json").read_text(encoding="utf-8")); _v["kaliplar"] = [k for k in _v["kaliplar"] if not k.get("supheli")]
CUMLE = {tuple(no[w] for w in s): c for s, c, _ in kaliplar.ac(_v)}
BOY = {n: np.array([s for s in CUMLE if len(s) == n]) for n in {len(s) for s in CUMLE}}


class Veri:
    def __init__(s, ad):
        d = dict(np.load(K / f"data/onbellek/{ad}.npz")); s.x = d["x"].astype(np.float32); s.boy = d["boy"]; s.y = d["y"]
        s.bas = np.cumsum(s.boy) - s.boy; s.kisi = np.array([a.split("_")[0] for a in d["ad"]])
        s.yer = {}
        for i, (a, b) in enumerate(zip(s.kisi, s.y)): s.yer.setdefault((a, int(b)), []).append(i)
    def klip(s, i): return s.x[s.bas[i]:s.bas[i] + s.boy[i]]


def etkin(v, sinir=1.0):
    return ((v[:, 98] > .5) & (v[:, 1] < sinir)) | ((v[:, 99] > .5) & (v[:, 43] < sinir))


def akis(klipler, r, dur, fps, bozuk, akici=False):
    """dur: isaretler arasi sure (sn), (en az, en cok). Zaman ekseni 30 FPS uretilir, sonra fps'e indirilir."""
    global SINIR
    p = []
    def bekle(a, b, n):  # a'dan b'ye el gecisi + dinlenmede kucuk oynama
        w = np.linspace(0, 1, n + 2)[1:-1, None]; g = np.clip((w - .3) / .4, 0, 1); z = a * (1 - g) + b * g
        z[:, 98:] = np.where(w < .5, a[98:], b[98:]); z[:, :98] += r.normal(0, .005, (n, 98))
        z[:, :42] *= z[:, 98:99]; z[:, 42:84] *= z[:, 99:]; return z.astype(np.float32)
    if akici:  # eller isaretler arasinda dinlenmeye inmez: ic uclardaki dinlenme kesilir
        kk = []
        for i, k in enumerate(klipler):
            e = np.where(etkin(k))[0]; a, b = (e[0], e[-1] + 1) if len(e) > 5 else (0, len(k))
            kk.append(k[(a if i else 0):(b if i + 1 < len(klipler) else len(k))])
        klipler = kk
    ger = []; p.append(bekle(klipler[0][0], klipler[0][0], 20))
    for i, k in enumerate(klipler):
        e = np.where(etkin(k))[0]; L = sum(map(len, p)); ger.append((L + e[0], L + e[-1]) if len(e) else (L, L + len(k)))
        p.append(k); s = klipler[i + 1][0] if i + 1 < len(klipler) else k[-1]
        p.append(bekle(k[-1], s, int(30 * (r.uniform(*dur) if i + 1 < len(klipler) else 1.5))))
    SINIR = [(a / 30, b / 30) for a, b in ger]; v = np.concatenate(p); f = r.uniform(*fps) if isinstance(fps, tuple) else fps
    t = np.cumsum(r.uniform(.8, 1.2, int(len(v) / 30 * f * 1.3)) / f); t = t[t < (len(v) - 1) / 30]
    v = v[(t * 30).round().astype(int)].copy()
    if bozuk:
        ok = v[:, 98:] * (r.random((len(v), 2)) > r.uniform(0, .3)); v[:, :98] += r.normal(0, r.uniform(0, .04), (len(v), 98))
        v[:, 1:98:2] *= r.uniform(.75, 1.25); v[:, 98:] = ok; v[:, :42] *= ok[:, :1]; v[:, 42:84] *= ok[:, 1:]
    return v, t


def ayir(v, t, on=8, basla=2, bosluk=.6, encok=6., enaz=12, sinir=1.0):
    """SegmentTracker.kt ile ayni durum makinesi."""
    e = etkin(v, sinir); seg = []; ic = False; pre = []; run = 0
    for i in range(len(v)):
        if not ic:
            pre = (pre + [i])[-on:] if on else [i]; run = run + 1 if e[i] else 0
            if run >= basla: ic = True; s0 = pre[0]; son = bas = t[i]
        else:
            if e[i]: son = t[i]
            if t[i] - son >= bosluk or t[i] - bas >= encok:
                if i + 1 - s0 >= enaz: seg.append((s0, i + 1))
                ic = False; pre = []; run = 0
    return seg


def girdi(v):
    """kirp() + 64 kareye dogrusal ornekleme"""
    g = np.where((v[:, 98:] > .5).any(1))[0]
    if len(g):
        k = v[max(g[0] - 1, 0):min(g[-1] + 2, len(v))]; v = k if len(k) >= 8 else v
    u = np.linspace(0, len(v) - 1, 64); a = np.floor(u).astype(int); b = np.minimum(a + 1, len(v) - 1); w = (u - a)[:, None]
    z = v[a] * (1 - w) + v[b] * w; z[:, 98:] = z[:, 98:] > .5; return z.astype(np.float32)


def coz(P, esik=.10):
    """Cumle motoru: (cumle anahtari ya da None)"""
    if len(P) not in BOY: return None
    b = BOY[len(P)]; L = np.log(P + 1e-6); t = sum(L[j, b[:, j]] for j in range(len(P))) / len(P); e = t.argmax()
    return tuple(b[e]) if t[e] >= np.log(esik) else None


def cumle_kur(d, r, tekrar):
    out = []
    for k in sorted(set(d.kisi)):
        for s in CUMLE:
            if all((k, w) in d.yer for w in s):
                out += [(s, [int(r.choice(d.yer[k, w])) for w in s]) for _ in range(tekrar)]
    return out


def disi_kur(d, r, tekrar):
    """Kalip disi 1-3 isaretlik diziler: yarisi 226 kelimeden, yarisi kaliplarda gecen kelimelerden."""
    kw = {w for s in CUMLE for w in s}; out = []
    for k in sorted(set(d.kisi)):
        h = sorted({b for a, b in d.yer if a == k}); hk = [w for w in h if w in kw]
        while sum(1 for x in out if x[2] == k) < 150 * tekrar:
            s = tuple(int(q) for q in r.choice(hk if r.random() < .5 else h, r.choice([1, 2, 3], p=[.2, .5, .3])))
            if s not in CUMLE: out.append((s, [int(r.choice(d.yer[k, w])) for w in s], k))
    return [x[:2] for x in out]
