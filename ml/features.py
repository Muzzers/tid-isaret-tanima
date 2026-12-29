"""Nokta dosyasindan (.npz) model girdisine giden yol: normalizasyon, sabit uzunluk, artirma, batch.

Girdi extract_keypoints.py ciktisidir. Normalizasyon PLAN.md / PDF denklem 1: omuz ortasina oteleme +
omuz genisligine bolme. Telefondaki on isleme (SignClassifier.kt) bu dosyadaki adimlarin aynisidir;
burada bir sey degisirse orada da degismeli.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
T_FIXED = 64


def normalize(d):
    hands, pose = d["hands"].copy(), d["pose"].copy()
    hok, pok = d["hand_ok"], d["pose_ok"]
    sh_l, sh_r = pose[:, 1, :2], pose[:, 2, :2]  # sol/sag omuz
    center = (sh_l + sh_r) / 2
    scale = np.linalg.norm(sh_l - sh_r, axis=1)
    # omuz bulunamayan kareler: son gecerli degeri tasi, yoksa 1
    good = pok & (scale > 1e-4)
    if not good.any():
        center[:] = 0.5
        scale[:] = 0.3
    else:
        idx = np.where(good, np.arange(len(good)), 0)
        np.maximum.accumulate(idx, out=idx)
        first = np.argmax(good)
        idx[: first + 1] = first
        center, scale = center[idx], scale[idx]
    hands = (hands[..., :2] - center[:, None, None, :]) / scale[:, None, None, None]
    pose = (pose[..., :2] - center[:, None, :]) / scale[:, None, None]
    hands = hands * hok[:, :, None, None]  # eksik el = 0
    return hands.astype(np.float32), pose.astype(np.float32), hok.astype(np.float32)


def resample(x, t_out):
    t = len(x)
    idx = np.linspace(0, t - 1, t_out)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (idx - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return x[lo] * (1 - w) + x[hi] * w


def fix_length(hands, pose, hok):
    return (resample(hands, T_FIXED).astype(np.float32), resample(pose, T_FIXED).astype(np.float32),
            (resample(hok, T_FIXED) > 0.5).astype(np.float32))


def featurize(path):
    """Normalize edilmis ham dizi (degisken uzunluk); sabit uzunluga batch sirasinda getirilir."""
    return normalize(np.load(path))  # [T,2,21,2], [T,7,2], [T,2]


def to_vec(hands, pose, hok):
    t = len(hands)
    v = np.concatenate([hands.reshape(t, -1), pose.reshape(t, -1), hok], axis=1)  # 84+14+2=100
    return v.astype(np.float32)


def load_split(kp_dir, split, label_map, labels_csv):
    X, y = [], []
    for name, lab in csv.reader(open(labels_csv)):
        lab = int(lab)
        if lab not in label_map:
            continue
        f = Path(kp_dir) / split / f"{name}.npz"
        if f.exists():
            X.append(featurize(f))
            y.append(label_map[lab])
    return X, np.array(y)


def asl_citizen_glosses(root=ROOT / "data" / "asl_citizen"):
    """ASL Citizen egitim bolmesindeki isaretler (alfabetik); on egitimde sinif listesi."""
    with open(Path(root) / "splits" / "train.csv", encoding="utf-8") as f:
        return sorted({r["Gloss"] for r in csv.DictReader(f)})


def load_asl_citizen(split, label_map, root=ROOT / "data" / "asl_citizen"):
    """ASL Citizen (Amerikan Isaret Dili) noktalari; extract_asl_citizen.py ciktisi. Yalnizca on egitimde."""
    X, y = [], []
    with open(Path(root) / "splits" / f"{split}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Gloss"] not in label_map:
                continue
            npz = Path(root) / "keypoints" / split / (Path(r["Video file"]).stem + ".npz")
            if npz.exists():
                d = el_gorunen_kisim(dict(np.load(npz)))
                if d is not None:
                    X.append(normalize(d))
                    y.append(label_map[r["Gloss"]])
    return X, np.array(y)


def el_gorunen_kisim(d, pay=2, en_az=6):
    """Web kamerasi kayitlarinda eller isaret disinda kadrajin altinda kaliyor; videoyu elin ilk ve son
    gorundugu kareye (+- pay) kirpar. Telefonda CameraPlatformView.kirp ayni seyi yapar."""
    var = np.where(d["hand_ok"].any(1))[0]
    if len(var) == 0:
        return None
    a, b = max(var[0] - pay, 0), min(var[-1] + pay + 1, len(d["hand_ok"]))
    if b - a < en_az:
        return None
    return {k: v[a:b] for k, v in d.items()}


def isaret_araligi(bilek, var, hareket=0.09, pay=0.15, en_az=8):
    """Isaretin basladigi ve bittigi kare; bilek [T,2,2] ve var [T,2] normalize edilmis kayittan gelir.
    Bir kare, el hareket ediyorsa ya da dinlendigi yerden yukaridaysa isarete aittir. Dinlenme yeri kaydin
    basindan ve sonundan olculur; boylece masada duran el de bekliyor sayilir."""
    t = len(bilek)
    if t < 2 * en_az:
        return 0, t
    n = max(3, t // 10)
    isaret = np.zeros(t, bool)
    for s in range(2):
        gorunen = np.where(var[:, s])[0]
        if len(gorunen) < 3:
            continue
        # uc karelik ortanca: tek karelik sicramalar hareket sayilmasin
        yer = np.pad(bilek[gorunen, s], ((1, 1), (0, 0)), "edge")
        yer = np.median([yer[:-2], yer[1:-1], yer[2:]], axis=0)
        yol = np.linalg.norm(np.diff(yer, axis=0, prepend=yer[:1]), axis=1)
        y = yer[:, 1]
        dinlenme = max(np.median(y[:n]), np.median(y[-n:]))
        isaret[gorunen[(yol > hareket) | (y < min(1.05, max(0.6, dinlenme - pay)))]] = True
    kareler = np.where(isaret)[0]
    if len(kareler) < en_az:
        return 0, t
    a, b = kareler[0] - 3, min(kareler[-1] + 4, t)
    a = 0 if a < en_az else a  # kisa bekleme zarar vermiyor
    b = t if t - b < en_az else b
    return (a, b) if b - a >= en_az else (0, t)


def beklemeyi_kes(d):
    """Isaretten once ve sonra ellerin hareketsiz bekledigi kareleri atar (SignClassifier.beklemeyiKes ile ayni)."""
    hands, _, hok = normalize(d)
    a, b = isaret_araligi(hands[:, :, 0], hok > 0.5)
    return {k: v[a:b] for k, v in d.items()}


def aynala(hands, pose, hok):
    """Ayna goruntusu (normalize edilmis koordinatlarda): x -> -x, sol/sag el ve govde noktalari yer
    degistirir. Solak isaretci isareti zaten ayna goruntusuyle yapar; anlam degismez. AUTSL videolari
    aynali (Kinect), web kamerasi ve telefon kayitlari aynasiz oldugu icin egitimde ikisi de gosterilir."""
    hands = hands[:, ::-1].copy()
    hands[..., 0] *= -1
    pose = pose[:, [0, 2, 1, 4, 3, 6, 5]].copy()
    pose[..., 0] *= -1
    return hands, pose, hok[:, ::-1].copy()


def canli_bozulma(hands, pose, hok, rng):
    """Telefonla canli kullanimdaki farklar (ml/saglamlik_testi.py ile olculdu): kayit basinda/sonunda
    eller asagida bekleme, elin bazi karelerde bulunamamasi, nokta titremesi. Her biri ayri olasilikla."""
    t = len(hands)
    if rng.random() < 0.5:  # bos kareler: kayit erken basladi / gec bitti
        n0, n1 = (int(t * rng.uniform(0, 0.4)) if rng.random() < 0.5 else 0 for _ in range(2))
        def bekle(n, p0):
            return (np.zeros((n, 2, 21, 2), np.float32),
                    np.repeat(p0[None], n, 0) + rng.normal(0, 0.01, (n, 7, 2)).astype(np.float32),
                    np.zeros((n, 2), np.float32))
        if n0:
            bh, bp, bk = bekle(n0, pose[0])
            hands, pose, hok = np.concatenate([bh, hands]), np.concatenate([bp, pose]), np.concatenate([bk, hok])
        if n1:
            bh, bp, bk = bekle(n1, pose[-1])
            hands, pose, hok = np.concatenate([hands, bh]), np.concatenate([pose, bp]), np.concatenate([hok, bk])
    if rng.random() < 0.5:  # el kaybi
        hok = hok * (rng.random(hok.shape) > rng.uniform(0, 0.3))
    if rng.random() < 0.5:  # titreme
        sd = rng.uniform(0, 0.04)
        hands = hands + rng.normal(0, sd, hands.shape).astype(np.float32)
        pose = pose + rng.normal(0, sd, pose.shape).astype(np.float32)
    return hands * hok[:, :, None, None], pose, hok.astype(np.float32)


def augment(hands, pose, hok, rng, ayna=False, saglam=False):
    """Egitimde: zamansal seyreltme (telefonun dusuk kare hizini taklit eder), kirpma,
    rastgele olcek, +-10 derece donme, kaydirma; ayna=True ise yarim olasilikla ayna goruntusu.
    saglam=True ise canli kullanim bozulmalari ve kamera acisi icin dikey olcek de eklenir."""
    if ayna and rng.random() < 0.5:
        hands, pose, hok = aynala(hands, pose, hok)
    if saglam:
        hands, pose, hok = canli_bozulma(hands, pose, hok, rng)
    t = len(hands)
    stride = int(rng.choice([1, 1, 2, 3]))  # 30 FPS / 15 FPS / 10 FPS
    idx = np.arange(int(rng.integers(0, stride)), t, stride)
    if len(idx) >= 8:
        hands, pose, hok = hands[idx], pose[idx], hok[idx]
    t = len(hands)
    cut = int(t * 0.1)
    t0 = int(rng.integers(0, cut + 1)); t1 = t - int(rng.integers(0, cut + 1))
    hands, pose, hok = fix_length(hands[t0:t1], pose[t0:t1], hok[t0:t1])
    a = np.deg2rad(rng.uniform(-10, 10))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    s = rng.uniform(0.9, 1.1)
    shift = rng.normal(0, 0.05, 2).astype(np.float32)
    S = np.array([s, s * (rng.uniform(0.7, 1.3) if saglam else 1.0)], np.float32)  # kamera asagidan/yukaridan
    hands = (hands @ R.T) * S + shift
    pose = (pose @ R.T) * S + shift
    hands = hands * hok[:, :, None, None]
    return hands, pose, hok


def batches(X, y, bs, rng, train, ayna=False, saglam=False):
    import torch  # yalnizca burada gerekli; numpy kismi ml/.venv-convert'te de calissin

    order = rng.permutation(len(X)) if train else np.arange(len(X))
    for i in range(0, len(X), bs):
        ids = order[i : i + bs]
        vecs = []
        for j in ids:
            h, p, k = X[j]
            h, p, k = augment(h, p, k, rng, ayna, saglam) if train else fix_length(h, p, k)
            vecs.append(to_vec(h, p, k))
        yield torch.tensor(np.stack(vecs)), torch.tensor(y[ids])


def load_sign_names(csv_path):
    """Sinif no -> Turkce kelime (docs/SignList_ClassId_TR_EN.csv)."""
    names = {}
    if not Path(csv_path).exists():
        return names
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names[int(row["ClassId"])] = row["TR"]
    return names
