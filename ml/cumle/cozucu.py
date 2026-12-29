"""Birlesik cozucu: butun akisi alir, olasi kesim noktalarindan parcalar uretir, model hepsini okur,
kaliplarla en tutarli (bolunme + cumle) ciftini secer. Kotlin/Dart'a tasinacak kadar basit tutuldu."""
import numpy as np, akis
CS = list(akis.CUMLE); UZ = np.array([len(s) for s in CS]); EN = UZ.max(); SM = np.array([list(s) + [0] * (EN - len(s)) for s in CS])
AYAR = dict(yok=1.6, seviye=(.15, .3, .5), enk=2, yakin=.25, encok=7, pay=3, mu=np.log(1.15), sd=.45, w=1., atla=4., eps=1e-4)


def yukseklik(v, yok):
    y = np.full(len(v), yok, np.float32)
    for e, b in ((98, 1), (99, 43)): y = np.where(v[:, e] > .5, np.minimum(y, v[:, b]), y)
    y = np.minimum(y, yok); q = np.pad(y, 1, mode="edge"); return np.minimum(np.minimum(q[:-2], q[1:-1]), q[2:])


def kesimler(v, t, A=AYAR):
    y = yukseklik(v, A["yok"]); R = np.percentile(y, 85); aday = []
    for s in A["seviye"]:
        d = np.concatenate([[0], (y >= R - s).astype(int), [0]]); f = np.diff(d); b, e = np.where(f == 1)[0], np.where(f == -1)[0]
        for i, j in zip(b, e):
            if i == 0 or j == len(y) or j - i < A["enk"]: continue
            m = y[i:j].max(); z = np.where(y[i:j] >= m - .03)[0]; aday.append((float(m), i + int(z[len(z) // 2])))
    if A.get("tepe"):  # yerel tepe: el iki yana gore en az 'tepe' kadar asagida
        for i in range(1, len(y) - 1):
            if y[i] >= y[i - 1] and y[i] > y[i + 1]:
                sol = sag = y[i]; j = i - 1
                while j >= 0 and y[j] <= y[i]: sol = min(sol, y[j]); j -= 1
                j = i + 1
                while j < len(y) and y[j] <= y[i]: sag = min(sag, y[j]); j += 1
                if y[i] - max(sol, sag) >= A["tepe"]: aday.append((float(y[i]), i))
    sec = []
    for m, c in sorted(aday, reverse=True):
        if all(abs(t[c] - t[k]) >= A["yakin"] for k in sec): sec.append(c)
    sec = sec[:A["encok"]]
    if A.get("ara"):  # 'uzun' saniyeden uzun kesintisiz etkin bolumde el yuksekligi kesim gostermiyorsa esit aralikli kesim ekle
        et = y < R - .15; k = [0] + sorted(sec) + [len(v)]; ek = []
        for a, b in zip(k, k[1:]):
            q = np.where(et[a:b])[0]
            if len(q) < 2: continue
            a2, b2 = a + int(q[0]), a + int(q[-1]); u = t[b2] - t[a2]
            if u < A["uzun"]: continue
            n = min(int(round(u / A["ara"])), 6); ek += [int(np.searchsorted(t, t[a2] + u * z / n)) for z in range(1, n)]
        sec = sorted(set(sec) | set(ek))
    return y, R, [0] + sorted(sec) + [len(v)]


def parcalar(v, t, A=AYAR):
    """[(i, j, bas, son, etkin sure)] ve her dilimin etkin suresi"""
    y, R, k = kesimler(v, t, A); et = y < R - .15; dt = np.median(np.diff(t)); P = []; bos = []
    for i in range(len(k) - 1): bos.append(et[k[i]:k[i + 1]].sum() * dt)
    for i in range(len(k) - 1):
        for j in range(i + 1, len(k)):
            q = np.where(et[k[i]:k[j]])[0]
            if len(q) < 2: continue
            a, b = k[i] + q[0], k[i] + q[-1] + 1; s = t[b - 1] - t[a] + dt
            if s < .2 or s > 4.5: continue
            P.append((i, j, max(k[i], a - A["pay"]), min(k[j], b + A["pay"]), s))
    return len(k) - 1, P, bos


def coz(n, P, bos, L, A=AYAR, red=None):
    """L: parca basina log olasilik [N,226]. Doner: (cumle no, puan/isaret, yol)"""
    M = len(CS); B = np.full((n + 1, EN + 1, M), -1e9, np.float32); B[0, 0] = 0; geri = {}
    G = {}
    for q, (i, j, a, b, s) in enumerate(P): G.setdefault(j, []).append((i, L[q] - A["w"] * .5 * ((np.log(s) - A["mu"]) / A["sd"]) ** 2))
    for j in range(1, n + 1):
        B[j] = B[j - 1] - A["atla"] * bos[j - 1]
        for i, l in G.get(j, []):
            for m in range(EN): B[j, m + 1] = np.maximum(B[j, m + 1], np.where(m < UZ, B[i, m] + l[SM[:, m]], -1e9))
    p = B[n, UZ, np.arange(M)] / UZ; e = int(p.argmax()); return e, float(p[e])


def hazirla(A, ayar=AYAR):
    X, bilgi = [], []
    for s, v, t in A:
        n, P, bos = parcalar(v, t, ayar); bilgi.append((n, P, bos, len(X)))
        X += [akis.girdi(v[a:b]) for _, _, a, b, _ in P]
    return np.stack(X), bilgi


def olc(A, bilgi, P, ayar=AYAR, esikler=(-99,)):
    L = np.log(P + ayar["eps"]); o = []
    for (s, v, t), (n, pr, bos, b) in zip(A, bilgi):
        if not pr: o.append((False, -99.)); continue
        e, p = coz(n, pr, bos, L[b:b + len(pr)], ayar); o.append((akis.CUMLE[CS[e]] == akis.CUMLE.get(tuple(s)), p))
    d = np.array([x[0] for x in o]); p = np.array([x[1] for x in o])
    return {q: (100 * (d & (p >= q)).mean(), 100 * (~d & (p >= q)).mean()) for q in esikler}, d, p
