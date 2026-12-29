"""checkpoint -> cikti/<ad>_fp32.tflite, _int8.tflite. Girdi [1,64,100], cikti [1,227] logit (227. = tek bir isaret degil).
   1) .venv:          python ml/cumle/tflite_cevir.py disa <ad>    (agirlik + torch ciktilari)
   2) .venv-convert:  python ml/cumle/tflite_cevir.py cevir <ad>"""
import sys, math, os, tempfile
from pathlib import Path
import numpy as np
K = Path(__file__).resolve().parents[2]; O = K / "cikti"; O.mkdir(exist_ok=True)
is_, ad = sys.argv[1:3]; kume = sys.argv[3] if len(sys.argv) > 3 else "test"
if is_ == "disa":
    import torch, egitim
    c = torch.load(K / "checkpoints" / f"{ad}.pt", map_location="cpu"); d = dict(np.load(K / "data/onbellek" / f"{kume}.npz"))
    m = egitim.yukle_model(ad)
    with torch.no_grad(): z = torch.cat([m(torch.tensor(d["sabit"][i:i + 512], device="cuda")) for i in range(0, len(d["y"]), 512)]).cpu().numpy()
    np.savez(O / f"{ad}_w.npz", **{k.replace(".", "__"): v.numpy() for k, v in c["state"].items()}, D=c["ayar"]["d"], KAT=c["ayar"]["katman"], EK=c["ayar"]["ek"])
    np.savez(O / f"{ad}_ref.npz", x=d["sabit"], y=d["y"], z=z); print("torch dogruluk", (z.argmax(1) == d["y"]).mean()); sys.exit()
import tensorflow as tf, keras
from keras import layers
W = dict(np.load(O / f"{ad}_w.npz")); D, KAT, EK, H = int(W["D"]), int(W["KAT"]), bool(W["EK"]), 4
gelu = lambda t: keras.activations.gelu(t, approximate=False)


class Ozellik(layers.Layer):
    def call(s, x):
        a, b = x[:, :, :42], x[:, :, 42:84]
        bilek = tf.concat([tf.tile(a[:, :, :2], [1, 1, 21]), tf.tile(b[:, :, :2], [1, 1, 21])], -1)
        hiz = tf.concat([x[:, :1, :98] * 0., x[:, 1:, :98] - x[:, :-1, :98]], 1)
        return tf.concat([x, (x[:, :, :84] - bilek) * 3., hiz * 3.], -1)


class Konum(layers.Layer):
    def call(s, x):
        p = np.arange(32, dtype=np.float32)[:, None] * np.exp(np.arange(0, D, 2, dtype=np.float32) * (-math.log(10000.) / D)); e = np.zeros((1, 32, D), np.float32)
        e[0, :, 0::2], e[0, :, 1::2] = np.sin(p), np.cos(p); return x + tf.constant(e)


inp = keras.Input((64, 100)); x = Ozellik()(inp) if EK else inp; con = []
for k, (f, n, st) in enumerate([(D // 2, 5, 1), (D, 3, 2), (D, 3, 1)]):
    if st == 2: x = layers.ZeroPadding1D(1)(x)
    c, b = layers.Conv1D(f, n, strides=st, padding="valid" if st == 2 else "same"), layers.BatchNormalization(epsilon=1e-5)
    x = layers.Activation(gelu)(b(c(x))); con.append((c, b))
x = Konum()(x); kat = []
for _ in range(KAT):
    n1, n2, mha, f1, f2 = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5), layers.MultiHeadAttention(H, D // H), layers.Dense(2 * D, activation=gelu), layers.Dense(D)
    y = n1(x); x = layers.Add()([x, mha(y, y)]); x = layers.Add()([x, f2(f1(n2(x)))]); kat.append((n1, n2, mha, f1, f2))
sn, son = layers.LayerNormalization(epsilon=1e-5), layers.Dense(len(W["out__bias"]))
model = keras.Model(inp, son(sn(layers.GlobalAveragePooling1D()(x))))
for (c, b), (i, j) in zip(con, [(0, 1), (4, 5), (7, 8)]):
    c.set_weights([W[f"conv__{i}__weight"].transpose(2, 1, 0), W[f"conv__{i}__bias"]]); b.set_weights([W[f"conv__{j}__{n}"] for n in ("weight", "bias", "running_mean", "running_var")])
hd = D // H
for l, (n1, n2, mha, f1, f2) in enumerate(kat):
    g = lambda n: W[f"transformer__layers__{l}__{n}"]
    q = [z for w, b in zip(np.split(g("self_attn__in_proj_weight"), 3), np.split(g("self_attn__in_proj_bias"), 3)) for z in (w.T.reshape(D, H, hd), b.reshape(H, hd))]
    mha.set_weights(q + [g("self_attn__out_proj__weight").T.reshape(H, hd, D), g("self_attn__out_proj__bias")])
    for a, n in ((n1, "norm1"), (n2, "norm2")): a.set_weights([g(n + "__weight"), g(n + "__bias")])
    for a, n in ((f1, "linear1"), (f2, "linear2")): a.set_weights([g(n + "__weight").T, g(n + "__bias")])
sn.set_weights([W["norm__weight"], W["norm__bias"]]); son.set_weights([W["out__weight"].T, W["out__bias"]])
R = np.load(O / f"{ad}_ref.npz"); print("Keras-torch en buyuk fark", np.abs(model.predict(R["x"][:256], verbose=0) - R["z"][:256]).max())
kay = Path(tempfile.mkdtemp()) / "m"; model.export(str(kay), input_signature=[tf.TensorSpec([1, 64, 100], tf.float32)], verbose=False)
import time
for n in ("fp32", "int8"):
    cv = tf.lite.TFLiteConverter.from_saved_model(str(kay))
    if n == "int8": cv.optimizations = [tf.lite.Optimize.DEFAULT]
    b = cv.convert(); (O / f"{ad}_{n}.tflite").write_bytes(b)
    it = tf.lite.Interpreter(model_content=b, num_threads=4); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; z = []; t = time.time()
    for q in R["x"]: it.set_tensor(i["index"], q[None]); it.invoke(); z.append(it.get_tensor(o["index"])[0])
    z = np.array(z); ops = sorted({d["op_name"] for d in it._get_ops_details()})
    print(f"{n}: {len(b) / 1e6:.2f} MB, {i['shape']}->{o['shape']}, dogruluk {(z.argmax(1) == R['y']).mean():.4f} (torch {(R['z'].argmax(1) == R['y']).mean():.4f}), ayni tahmin {(z.argmax(1) == R['z'].argmax(1)).mean():.4f}, {1000 * (time.time() - t) / len(z):.1f} ms"); print("  islemler", ops)
