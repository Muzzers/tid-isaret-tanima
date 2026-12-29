"""Egitim icin akis parcalari (30 FPS): olumlu = akistaki isaretin gevsek siniri, olumsuz (226) = birden cok/yarim/arada kalan."""
import sys, numpy as np, akis
from concurrent.futures import ProcessPoolExecutor
RED = 226
def is_(a):
    kume, no, n = a; d = akis.Veri(kume); r = np.random.default_rng([7, no, len(kume)]); X, Y = [], []
    ks = sorted(set(d.kisi)); ix = {k: np.where(d.kisi == k)[0] for k in ks}
    et = {}
    while len(X) < n:
        c = r.choice(ix[r.choice(ks)], r.choice([2, 3])); akici = r.random() < .5; parca = []; yer = []; L = 0; onceki = None; kotu = False
        for q, i in enumerate(c):
            k = d.klip(i); e = np.where(akis.etkin(k))[0]
            if len(e) < 8: kotu = True; break
            a, b = (e[0], e[-1] + 1)
            if akici: s0, s1 = (max(a - r.integers(0, 4), 0) if q else 0), (min(b + r.integers(0, 4), len(k)) if q + 1 < len(c) else len(k)); k = k[s0:s1]; a -= s0; b -= s0
            if onceki is not None:
                m = int(30 * (r.uniform(.12, .5) if akici else r.uniform(0, .8))); w = np.linspace(0, 1, m + 2)[1:-1, None]; g = w if akici else np.clip((w - .3) / .4, 0, 1)
                z = onceki * (1 - g) + k[0] * g; z[:, 98:] = np.where(w < .5, onceki[98:], k[0][98:]); z[:, :42] *= z[:, 98:99]; z[:, 42:84] *= z[:, 99:]; parca.append(z.astype(np.float32)); L += m
            yer.append((L + a, L + b, int(d.y[i]))); parca.append(k); L += len(k); onceki = k[-1]
        if kotu: continue
        v = np.concatenate(parca)
        def ekle(a, b, y):
            a, b = max(int(a), 0), min(int(b), len(v))
            if b - a >= 8: X.append(v[a:b].astype(np.float16)); Y.append(y)
        for a, b, y in yer:
            ekle(a - r.integers(-2, 13), b + r.integers(-2, 13), y)
        for (a, b, _), (p, q, _) in zip(yer, yer[1:]):
            u = r.random(); A, B = b - a, q - p
            if u < .55: ekle(a + r.uniform(-.2, .35) * A, q - r.uniform(-.2, .35) * B, RED)
            elif u < .85: ekle(a + r.uniform(.55, .9) * A, p + r.uniform(.1, .45) * B, RED)
            else:
                s = r.uniform(.2, .45) * A; o = r.choice([a, b - s]); ekle(o, o + s, RED)
    return X, Y
if __name__ == "__main__":
    for kume, n in (("train", 6500), ("val", 1300)):
        with ProcessPoolExecutor(6) as p: o = list(p.map(is_, [(kume, j, n) for j in range(6)]))
        X = sum((a for a, _ in o), []); Y = np.array(sum((b for _, b in o), []))
        np.savez(akis.K / f"data/onbellek/akis_{kume}.npz", x=np.concatenate(X), boy=np.array([len(x) for x in X]), y=Y); print(kume, len(Y), "olumsuz", (Y == RED).sum(), "kare", sum(map(len, X)))
