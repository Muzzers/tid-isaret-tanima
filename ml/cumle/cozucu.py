"""Cümle çözücü: bir kayıtta art arda yapılan işaretleri ayırır ve en uygun cümleyi seçer.

1. Elin alçaldığı anlar olası kesim noktası sayılır.
2. İki kesim noktası arasında kalan her parça modele okutulur.
3. Parçaları ve kalıpları birlikte en iyi açıklayan cümle seçilir.

Telefondaki karşılığı app/lib/cozucu.dart; ikisi aynı sonucu vermeli.
"""

import numpy as np

import akis

CUMLELER = list(akis.CUMLE)
UZUNLUK = np.array([len(c) for c in CUMLELER])
EN_UZUN = UZUNLUK.max()
KELIMELER = np.array([list(c) + [0] * (EN_UZUN - len(c)) for c in CUMLELER])  # kısa cümleler 0 ile doldurulur

AYAR = {
    "yok": 1.6,  # el görünmüyorsa varsayılan yükseklik (aşağıda)
    "seviye": (0.15, 0.3, 0.5),  # dinlenme yüksekliğinin ne kadar üstü hâlâ "alçak" sayılır
    "enk": 2,  # alçak bölüm en az kaç kare sürmeli
    "yakin": 0.25,  # iki kesim arasındaki en az süre (sn)
    "encok": 7,  # en fazla kesim sayısı
    "pay": 3,  # parçanın iki ucuna eklenen kare
    "mu": np.log(1.15),  # bir işaretin beklenen süresi (sn, log)
    "sd": 0.45,
    "w": 1.0,  # süre cezasının ağırlığı
    "atla": 4.0,  # okunmadan geçilen her saniyenin cezası
    "eps": 1e-4,
}
# Uygulamadaki ayarlar. EK_KESIM, ilk denemede emin olunamazsa ikinci denemede kullanılır.
UYGULAMA = {**AYAR, "atla": 8.0, "w": 0.25, "seviye": (0.1, 0.2, 0.35, 0.5, 0.7), "tepe": 0.05}
EK_KESIM = {**UYGULAMA, "uzun": 1.5, "ara": 0.6}


def yukseklik(kareler, yok):
    """Kare başına en yukarıdaki bileğin yüksekliği (aşağı doğru artar), üç karelik en küçükle yumuşatılmış."""
    y = np.full(len(kareler), yok, np.float32)
    for el_var, bilek_y in ((98, 1), (99, 43)):
        y = np.where(kareler[:, el_var] > 0.5, np.minimum(y, kareler[:, bilek_y]), y)
    y = np.minimum(y, yok)
    dolgulu = np.pad(y, 1, mode="edge")
    return np.minimum(np.minimum(dolgulu[:-2], dolgulu[1:-1]), dolgulu[2:])


def _alcak_bolumler(y, dinlenme, ayar):
    """Elin dinlenme yüksekliğine yaklaştığı bölümlerin ortası."""
    adaylar = []
    for seviye in ayar["seviye"]:
        alcak = np.concatenate([[0], (y >= dinlenme - seviye).astype(int), [0]])
        degisim = np.diff(alcak)
        for bas, son in zip(np.where(degisim == 1)[0], np.where(degisim == -1)[0]):
            if bas == 0 or son == len(y) or son - bas < ayar["enk"]:
                continue
            en_alt = y[bas:son].max()
            en_alttakiler = np.where(y[bas:son] >= en_alt - 0.03)[0]
            adaylar.append((float(en_alt), bas + int(en_alttakiler[len(en_alttakiler) // 2])))
    return adaylar


def _kisa_inisler(y, en_az):
    """El tam inmese de iki yanına göre en az `en_az` kadar alçaldığı kareler."""
    adaylar = []
    for i in range(1, len(y) - 1):
        if y[i] < y[i - 1] or y[i] <= y[i + 1]:
            continue
        sol = sag = y[i]
        j = i - 1
        while j >= 0 and y[j] <= y[i]:
            sol = min(sol, y[j])
            j -= 1
        j = i + 1
        while j < len(y) and y[j] <= y[i]:
            sag = min(sag, y[j])
            j += 1
        if y[i] - max(sol, sag) >= en_az:
            adaylar.append((float(y[i]), i))
    return adaylar


def _esit_aralikli(etkin, zaman, kesim, ayar):
    """El hiç inmeden uzun süren bölümlere eşit aralıklı kesimler ekler."""
    ekler = []
    for a, b in zip(kesim, kesim[1:]):
        kareler = np.where(etkin[a:b])[0]
        if len(kareler) < 2:
            continue
        bas, son = a + int(kareler[0]), a + int(kareler[-1])
        sure = zaman[son] - zaman[bas]
        if sure < ayar["uzun"]:
            continue
        adet = min(int(round(sure / ayar["ara"])), 6)
        ekler += [int(np.searchsorted(zaman, zaman[bas] + sure * k / adet)) for k in range(1, adet)]
    return ekler


def kesimler(kareler, zaman, ayar=AYAR):
    """(yükseklik, dinlenme yüksekliği, kesim noktaları)"""
    y = yukseklik(kareler, ayar["yok"])
    dinlenme = np.percentile(y, 85)
    adaylar = _alcak_bolumler(y, dinlenme, ayar)
    if ayar.get("tepe"):
        adaylar += _kisa_inisler(y, ayar["tepe"])

    # En alçaktan başlayarak, birbirine fazla yakın olmayanlar alınır.
    secilen = []
    for _, kare in sorted(adaylar, reverse=True):
        if all(abs(zaman[kare] - zaman[k]) >= ayar["yakin"] for k in secilen):
            secilen.append(kare)
    secilen = secilen[: ayar["encok"]]

    n = len(kareler)
    if ayar.get("ara"):
        ekler = _esit_aralikli(y < dinlenme - 0.15, zaman, [0] + sorted(secilen) + [n], ayar)
        secilen = set(secilen) | set(ekler)
    return y, dinlenme, [0] + sorted(secilen) + [n]


def parcalar(kareler, zaman, ayar=AYAR):
    """Döner: dilim sayısı, parçalar [(ilk dilim, son dilim, baş, son, süre)], her dilimin etkin süresi."""
    y, dinlenme, kesim = kesimler(kareler, zaman, ayar)
    etkin = y < dinlenme - 0.15
    kare_suresi = np.median(np.diff(zaman))
    bos = [etkin[a:b].sum() * kare_suresi for a, b in zip(kesim, kesim[1:])]
    parca = []
    for i in range(len(kesim) - 1):
        for j in range(i + 1, len(kesim)):
            etkin_kareler = np.where(etkin[kesim[i] : kesim[j]])[0]
            if len(etkin_kareler) < 2:
                continue
            bas, son = kesim[i] + etkin_kareler[0], kesim[i] + etkin_kareler[-1] + 1
            sure = zaman[son - 1] - zaman[bas] + kare_suresi
            if 0.2 <= sure <= 4.5:
                parca.append((i, j, max(kesim[i], bas - ayar["pay"]), min(kesim[j], son + ayar["pay"]), sure))
    return len(kesim) - 1, parca, bos


def sure_puani(sure, ayar):
    """Parça bir işaretin olağan süresinden uzaklaştıkça küçülen puan."""
    return -(ayar["w"] * 0.5 * ((np.log(sure) - ayar["mu"]) / ayar["sd"]) ** 2)


def coz(dilim, parca, bos, log_p, ayar=AYAR):
    """En uygun cümle. log_p: parça başına 226 kelimenin log olasılığı. Döner: (cümle no, işaret başına puan)."""
    # puan[j, m, c]: ilk j dilim c cümlesinin ilk m işaretiyle açıklanırsa alınan en iyi puan
    puan = np.full((dilim + 1, EN_UZUN + 1, len(CUMLELER)), -1e9, np.float32)
    puan[0, 0] = 0
    biten = {}
    for sira, (i, j, _, _, sure) in enumerate(parca):
        biten.setdefault(j, []).append((i, log_p[sira] + sure_puani(sure, ayar)))
    for j in range(1, dilim + 1):
        puan[j] = puan[j - 1] - ayar["atla"] * bos[j - 1]
        for i, kelime_puani in biten.get(j, []):
            for m in range(EN_UZUN):
                yeni = np.where(m < UZUNLUK, puan[i, m] + kelime_puani[KELIMELER[:, m]], -1e9)
                puan[j, m + 1] = np.maximum(puan[j, m + 1], yeni)
    son = puan[dilim, UZUNLUK, np.arange(len(CUMLELER))] / UZUNLUK
    en_iyi = int(son.argmax())
    return en_iyi, float(son[en_iyi])


def hazirla(akislar, ayar=AYAR):
    """Akışların bütün parçalarını tek model girdisinde toplar; bilgi hangi parçanın hangi akıştan geldiğini tutar."""
    girdiler, bilgi = [], []
    for _, kareler, zaman in akislar:
        dilim, parca, bos = parcalar(kareler, zaman, ayar)
        bilgi.append((dilim, parca, bos, len(girdiler)))
        girdiler += [akis.girdi(kareler[bas:son]) for _, _, bas, son, _ in parca]
    return np.stack(girdiler), bilgi


def olc(akislar, bilgi, olasilik, ayar=AYAR):
    """Her akış için (cümle doğru mu, puan)."""
    log_p = np.log(olasilik + ayar["eps"])
    dogru, puanlar = [], []
    for (isaretler, _, _), (dilim, parca, bos, ilk) in zip(akislar, bilgi):
        if not parca:
            dogru.append(False)
            puanlar.append(-99.0)
            continue
        no, puan = coz(dilim, parca, bos, log_p[ilk : ilk + len(parca)], ayar)
        dogru.append(akis.CUMLE[CUMLELER[no]] == akis.CUMLE.get(tuple(isaretler)))
        puanlar.append(puan)
    return np.array(dogru), np.array(puanlar)
