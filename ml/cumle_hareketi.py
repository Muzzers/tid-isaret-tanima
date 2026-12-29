"""Kelime orneklerinden cumle hareketi: app/lib/hareket.dart ile ayni hesap. Dart testinin beklenen degerlerini yazar.

python ml/cumle_hareketi.py                          app/test/hareket_ornek.json
python ml/cumle_hareketi.py ben hasta doktor nerede  cumlenin karelerini cumle.png olarak cizer (matplotlib)
"""

import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[1]
_b = (K / "app/assets/reference.bin").read_bytes()
R = np.frombuffer(_b[16:], "<i2").reshape(struct.unpack("<3i", _b[4:16])) / 1000.0
AD = [r["TR"] for r in csv.DictReader(open(K / "docs/SignList_ClassId_TR_EN.csv", encoding="utf-8-sig"))]
BILEK = [(94, 95), (96, 97)]  # el 0 ve el 1'in bilegi


def aynala(v):
    v = v.copy()
    v[:, :98:2] *= -1
    for a, b, n in ((0, 42, 42), (86, 88, 2), (90, 92, 2), (94, 96, 2), (98, 99, 1)):
        v[:, a : a + n], v[:, b : b + n] = v[:, b : b + n].copy(), v[:, a : a + n].copy()
    return v


def etkinlik(v, el):
    x, y = BILEK[el]
    return (np.hypot(np.diff(v[:, x]), np.diff(v[:, y])).sum() * 10 + np.maximum(0, 1 - v[:, y]).sum()) / len(
        v
    )


def duzelt(v):
    v = v.copy()
    for s, (x, y) in enumerate(BILEK):
        hatali = (v[:, 98 + s] > 0.5) & (np.hypot(v[:, s * 42] - v[:, x], v[:, s * 42 + 1] - v[:, y]) > 0.35)
        iyi = np.where(~hatali)[0]
        for a, b in zip(iyi, iyi[1:]):
            for f in range(a + 1, b):
                o = (f - a) / (b - a)
                v[f, [x, y]] = v[a, [x, y]] * (1 - o) + v[b, [x, y]] * o
                v[f, 98 + s] = 0
    for s in (0, 1):
        var = np.where(v[:, 98 + s] > 0.5)[0]
        e = slice(s * 42, s * 42 + 42)
        for a, b in zip(var, var[1:]):
            for f in range(a + 1, b):
                o = (f - a) / (b - a)
                v[f, e] = v[a, e] * (1 - o) + v[b, e] * o
                v[f, 98 + s] = 1
    return v


def etkin_kisim(v):
    y = np.minimum(v[:, 95], v[:, 97])
    ust, alt = y.min(), y.max()
    if alt - ust < 0.25:
        return 0, len(v) - 1
    q = np.where(y <= ust + 0.6 * (alt - ust))[0]
    return int(q[0]), int(q[-1])


def gecis(a, b):
    n = int(np.clip(np.floor(6 + 5 * max(np.hypot(b[x] - a[x], b[y] - a[y]) for x, y in BILEK) + 0.5), 7, 14))
    cikti = []
    for i in range(1, n):
        t = i / n
        o = t * t * (3 - 2 * t)
        v = a * (1 - o) + b * o
        for s, (x, y) in enumerate(BILEK):
            av, bv = a[98 + s] > 0.5, b[98 + s] > 0.5
            if av == bv:
                v[98 + s] = float(av)
                continue
            k = a if av else b
            e = k[s * 42 : s * 42 + 42].copy()
            e[0::2] += v[x] - k[x]
            e[1::2] += v[y] - k[y]
            v[s * 42 : s * 42 + 42] = e
            v[98 + s] = float(o < 0.5 if av else o >= 0.5)
        cikti.append(v)
    return cikti


def birlestir(isaretler):
    F, aralik = [], []
    for i, c in enumerate(isaretler):
        v = duzelt(R[c])
        if etkinlik(v, 1) > 1.25 * etkinlik(v, 0):
            v = aynala(v)
        a, b = etkin_kisim(v)
        a = max(0, a - (8 if i == 0 else 1))
        b = min(len(v) - 1, b + (10 if i == len(isaretler) - 1 else 1))
        if F:
            F += gecis(F[-1], v[a])
        aralik.append([len(F), len(F) + b - a])
        F += list(v[a : b + 1])
    return np.array(F), aralik


def ornek_yaz():
    cikti = []
    for s in (
        "ben hasta doktor nerede",
        "ben yorgun",
        "sen nasil",
        "ben cay icmek",
        "cuma piknik var",
        "selam",
        "telefon nerede",
    ):
        no = [AD.index(w) for w in s.split()]
        F, ar = birlestir(no)
        orta = [ar[0][1] + 3] if len(ar) > 1 else []
        cikti.append(
            dict(
                isaretler=no,
                kare=len(F),
                araliklar=ar,
                degerler={str(k): F[k].round(4).tolist() for k in [0, *orta, len(F) // 2, len(F) - 1]},
            )
        )
    (K / "app/test/hareket_ornek.json").write_text(json.dumps(cikti))
    print(len(cikti), "ornek yazildi")


def ciz(kelimeler, yol="cumle.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F, ar = birlestir([AD.index(w) for w in kelimeler])
    fig, ax = plt.subplots(2, 12, figsize=(18, 4))
    for x, f in zip(ax.flat, np.linspace(0, len(F) - 1, 24).round().astype(int)):
        g = F[f, 84:98].reshape(7, 2)
        x.plot(*g[[6, 4, 2, 1, 3, 5]].T, c="gray")
        x.add_patch(plt.Circle(g[0], 0.3, fill=False, color="gray"))
        for s, renk in enumerate(("teal", "darkorange")):
            if F[f, 98 + s] > 0.5:
                p = F[f, s * 42 : s * 42 + 42].reshape(21, 2)
                for d in range(5):
                    x.plot(*p[[0, *range(4 * d + 1, 4 * d + 5)]].T, c=renk, lw=1)
        ad = [w for w, (a, b) in zip(kelimeler, ar) if a <= f <= b]
        x.set(xlim=(-1.4, 1.4), ylim=(2.1, -1.3), aspect="equal", title=ad[0] if ad else "geçiş")
        x.axis("off")
    plt.savefig(yol, dpi=90, bbox_inches="tight")
    print(yol)


if __name__ == "__main__":
    ciz(sys.argv[1:]) if sys.argv[1:] else ornek_yaz()
