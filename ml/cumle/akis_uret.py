"""Benzetim akislari: ayni kisinin kliplerinden kurulan kalip (disi=False) ve kalip disi (disi=True) diziler."""
import numpy as np, akis
from concurrent.futures import ProcessPoolExecutor
KOS = {"hizli": ((0, .3), False), "normal": ((.3, 1.), False), "normal_bozuk": ((.3, 1.), True), "akici": ((.2, .45), False, True), "akici_bozuk": ((.2, .45), True, True)}

def uret(a):
    kume, kos, parca, tekrar, disi = a
    d = akis.Veri(kume); r = np.random.default_rng([parca, sum(map(ord, kos))]); C = (akis.disi_kur if disi else akis.cumle_kur)(d, np.random.default_rng(5), tekrar)[parca::4]; dur, *bz = KOS[kos]
    return [(s, *akis.akis([d.klip(i) for i in ix], r, dur, (8., 14.), *bz)) for s, ix in C]

def akislar(kume, tekrar=1, kos=KOS, disi=False):
    with ProcessPoolExecutor(6) as p:
        o = list(p.map(uret, [(kume, k, j, tekrar, disi) for k in kos for j in range(4)]))
    return {k: sum(o[4 * i:4 * i + 4], []) for i, k in enumerate(kos)}
