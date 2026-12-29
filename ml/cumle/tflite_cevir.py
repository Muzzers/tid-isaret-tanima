"""Eğitilmiş modeli telefon biçimine çevirir: cikti/<ad>_fp32.tflite ve cikti/<ad>_int8.tflite

Girdi [1, 64, 100], çıktı [1, 227] logit; 227. çıktı "tek bir işaret değil". PyTorch ve TensorFlow ayrı ortamlarda
olduğu için iki adımdır:

    1) .venv:          python ml/cumle/tflite_cevir.py disa <ad>    ağırlıklar ve PyTorch çıktıları
    2) .venv-convert:  python ml/cumle/tflite_cevir.py cevir <ad>   Keras'ta aynı ağı kurup dönüştürme
"""

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[2]
CIKTI = KOK / "cikti"
BAS = 4  # dikkat başlığı sayısı


def disa_aktar(ad, kume):
    import torch

    import egitim

    kayit = torch.load(KOK / "checkpoints" / f"{ad}.pt", map_location="cpu")
    veri = np.load(KOK / "data/onbellek" / f"{kume}.npz")
    x, y = veri["sabit"], veri["y"]
    logit = egitim.cikti(egitim.yukle_model(ad), x).cpu().numpy()
    agirlik = {k.replace(".", "__"): v.numpy() for k, v in kayit["state"].items()}
    ayar = kayit["ayar"]
    np.savez(CIKTI / f"{ad}_w.npz", **agirlik, D=ayar["d"], KAT=ayar["katman"], EK=ayar["ek"])
    np.savez(CIKTI / f"{ad}_ref.npz", x=x, y=y, z=logit)
    print("torch dogruluk", (logit.argmax(1) == y).mean())


def keras_modeli(w):
    """egitim.Model'in Keras karşılığı, ağırlıkları aktarılmış olarak."""
    import keras
    import tensorflow as tf
    from keras import layers

    d, katman, ek = int(w["D"]), int(w["KAT"]), bool(w["EK"])

    def gelu(t):
        return keras.activations.gelu(t, approximate=False)

    class Ozellik(layers.Layer):
        def call(self, x):
            sol, sag = x[:, :, :42], x[:, :, 42:84]
            bilek = tf.concat([tf.tile(sol[:, :, :2], [1, 1, 21]), tf.tile(sag[:, :, :2], [1, 1, 21])], -1)
            hareket = tf.concat([x[:, :1, :98] * 0.0, x[:, 1:, :98] - x[:, :-1, :98]], 1)
            return tf.concat([x, (x[:, :, :84] - bilek) * 3.0, hareket * 3.0], -1)

    class Konum(layers.Layer):
        def call(self, x):
            frekans = np.exp(np.arange(0, d, 2, dtype=np.float32) * (-math.log(10000.0) / d))
            aci = np.arange(32, dtype=np.float32)[:, None] * frekans
            konum = np.zeros((1, 32, d), np.float32)
            konum[0, :, 0::2], konum[0, :, 1::2] = np.sin(aci), np.cos(aci)
            return x + tf.constant(konum)

    def norm():
        return layers.LayerNormalization(epsilon=1e-5)

    giris = keras.Input((64, 100))
    x = Ozellik()(giris) if ek else giris

    # Evrişimler; sayılar egitim.Model.conv içindeki katman sıraları
    for filtre, boy, adim, conv_no, bn_no in ((d // 2, 5, 1, 0, 1), (d, 3, 2, 4, 5), (d, 3, 1, 7, 8)):
        if adim == 2:  # Keras'ın "same" dolgusu PyTorch'tan farklı, dolgu elle verilir
            x = layers.ZeroPadding1D(1)(x)
        conv = layers.Conv1D(filtre, boy, strides=adim, padding="valid" if adim == 2 else "same")
        bn = layers.BatchNormalization(epsilon=1e-5)
        x = layers.Activation(gelu)(bn(conv(x)))
        conv.set_weights([w[f"conv__{conv_no}__weight"].transpose(2, 1, 0), w[f"conv__{conv_no}__bias"]])
        bn.set_weights([w[f"conv__{bn_no}__{n}"] for n in ("weight", "bias", "running_mean", "running_var")])

    x = Konum()(x)
    bas_boyu = d // BAS
    for no in range(katman):

        def al(ad, no=no):
            return w[f"transformer__layers__{no}__{ad}"]

        norm1, norm2 = norm(), norm()
        dikkat = layers.MultiHeadAttention(BAS, bas_boyu)
        ileri1, ileri2 = layers.Dense(2 * d, activation=gelu), layers.Dense(d)
        y = norm1(x)
        x = layers.Add()([x, dikkat(y, y)])
        x = layers.Add()([x, ileri2(ileri1(norm2(x)))])

        # PyTorch sorgu, anahtar ve değer ağırlıklarını tek matriste tutar
        agirlik = []
        for m, b in zip(np.split(al("self_attn__in_proj_weight"), 3), np.split(al("self_attn__in_proj_bias"), 3)):
            agirlik += [m.T.reshape(d, BAS, bas_boyu), b.reshape(BAS, bas_boyu)]
        agirlik += [al("self_attn__out_proj__weight").T.reshape(BAS, bas_boyu, d), al("self_attn__out_proj__bias")]
        dikkat.set_weights(agirlik)
        for katman_, ad in ((norm1, "norm1"), (norm2, "norm2")):
            katman_.set_weights([al(f"{ad}__weight"), al(f"{ad}__bias")])
        for katman_, ad in ((ileri1, "linear1"), (ileri2, "linear2")):
            katman_.set_weights([al(f"{ad}__weight").T, al(f"{ad}__bias")])

    son_norm, cikis = norm(), layers.Dense(len(w["out__bias"]))
    model = keras.Model(giris, cikis(son_norm(layers.GlobalAveragePooling1D()(x))))
    son_norm.set_weights([w["norm__weight"], w["norm__bias"]])
    cikis.set_weights([w["out__weight"].T, w["out__bias"]])
    return model


def denetle(ad, tflite, x, y, torch_logit):
    """Dönüşen modelin boyutu, doğruluğu ve PyTorch ile aynı tahmin oranı."""
    import tensorflow as tf

    yorumlayici = tf.lite.Interpreter(model_content=tflite, num_threads=4)
    yorumlayici.allocate_tensors()
    giris, cikis = yorumlayici.get_input_details()[0], yorumlayici.get_output_details()[0]
    basla, logit = time.time(), []
    for ornek in x:
        yorumlayici.set_tensor(giris["index"], ornek[None])
        yorumlayici.invoke()
        logit.append(yorumlayici.get_tensor(cikis["index"])[0])
    ms = 1000 * (time.time() - basla) / len(x)
    bulunan, beklenen = np.array(logit).argmax(1), torch_logit.argmax(1)
    print(f"{ad}: {len(tflite) / 1e6:.2f} MB, {giris['shape']}->{cikis['shape']}, {ms:.1f} ms")
    print(f"  dogruluk {(bulunan == y).mean():.4f} (torch {(beklenen == y).mean():.4f}), ", end="")
    print(f"ayni tahmin {(bulunan == beklenen).mean():.4f}")
    print("  islemler", sorted({i["op_name"] for i in yorumlayici._get_ops_details()}))


def cevir(ad):
    import tensorflow as tf

    model = keras_modeli(dict(np.load(CIKTI / f"{ad}_w.npz")))
    ref = np.load(CIKTI / f"{ad}_ref.npz")
    x, y, logit = ref["x"], ref["y"], ref["z"]
    print("Keras-torch en buyuk fark", np.abs(model.predict(x[:256], verbose=0) - logit[:256]).max())

    klasor = str(Path(tempfile.mkdtemp()) / "model")
    model.export(klasor, input_signature=[tf.TensorSpec([1, 64, 100], tf.float32)], verbose=False)
    for bicim in ("fp32", "int8"):
        donusturucu = tf.lite.TFLiteConverter.from_saved_model(klasor)
        if bicim == "int8":
            donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite = donusturucu.convert()
        (CIKTI / f"{ad}_{bicim}.tflite").write_bytes(tflite)
        denetle(bicim, tflite, x, y, logit)


if __name__ == "__main__":
    CIKTI.mkdir(exist_ok=True)
    if len(sys.argv) < 3 or sys.argv[1] not in ("disa", "cevir"):
        sys.exit(__doc__)
    if sys.argv[1] == "disa":
        disa_aktar(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "test")
    else:
        cevir(sys.argv[2])
