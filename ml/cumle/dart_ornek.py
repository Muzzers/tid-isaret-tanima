"""Dart çözücüsünün Python ile aynı sonucu verdiğini denetleyen örnekler (app/test/cozucu_ornek.json).

python ml/cumle/dart_ornek.py <model adı>
"""

import json
import sys

import numpy as np

import akis
import akis_uret
import cozucu
import esik


def bilek_yuksekligi(kareler):
    """Telefonun gönderdiği değer (SignClassifier.wristHeights): el yoksa 9."""
    y = np.full(len(kareler), 9.0, np.float32)
    for el_var, bilek_y in ((98, 1), (99, 43)):
        y = np.where(kareler[:, el_var] > 0.5, np.minimum(y, kareler[:, bilek_y]), y)
    return y


def main():
    kalip, kalip_disi = akis_uret.akislar("val"), akis_uret.akislar("val", disi=True)
    tahmin = esik.tahminci(sys.argv[1])
    secilen = [x for a in kalip.values() for x in a[3::300]] + [x for a in kalip_disi.values() for x in a[5::450]]
    ornekler = []
    for ayar in (cozucu.UYGULAMA, cozucu.EK_KESIM):
        for _, kareler, zaman in secilen:
            dilim, parca, bos = cozucu.parcalar(kareler, zaman, ayar)
            p = tahmin(np.stack([akis.girdi(kareler[bas:son]) for _, _, bas, son, _ in parca]))
            p = np.where(p < 5e-4, 0, np.round(p, 4))  # dosya küçük kalsın
            no, puan = cozucu.coz(dilim, parca, bos, np.log(p + ayar["eps"]), ayar)
            ornekler.append(
                {
                    "ek": ayar is cozucu.EK_KESIM,
                    "y": [float(v) for v in bilek_yuksekligi(kareler)],
                    "t": [float(v) for v in zaman],
                    "dilim": dilim,
                    "parca": [[int(v) for v in x[:4]] + [float(x[4])] for x in parca],
                    "p": [{str(i): float(satir[i]) for i in np.where(satir > 0)[0]} for satir in p],
                    "cumle": " ".join(map(str, cozucu.CUMLELER[no])),
                    "puan": puan,
                }
            )
    with open(akis.KOK / "app/test/cozucu_ornek.json", "w") as f:
        json.dump(ornekler, f)
    print(len(ornekler), "ornek")


if __name__ == "__main__":
    main()
