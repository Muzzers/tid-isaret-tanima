"""Telefonda on isleme paritesi icin: ilk N test orneginin HAM noktalarini ve Python tahminlerini
ikili dosyaya yazar (app/android/app/src/main/assets/selftest.bin).

Python tahmini uygulamaya gomulu .tflite modelinin KENDISIYLE hesaplanir; boylece fark yalnizca on
islemeden (Kotlin - Python) gelir ve checkpoint dosyasi gerekmez. Model degisince yeniden calistirin.

ml/.venv-convert (tensorflow) ile calisir:
    ml/.venv-convert/Scripts/python.exe ml/export_selftest.py

Her ornek: int T, int etiket, int python_tahmini, sonra T x [hands 2*21*2 float, pose 7*2 float,
hand_ok 2 float, pose_ok 1 float] (little-endian, noktalar 0-1 normalize goruntu koordinati).
"""
import argparse
import csv
import struct
from pathlib import Path

import numpy as np
import tensorflow as tf

from features import ROOT, fix_length, normalize, to_vec

N = 200
ASSETS = ROOT / "app" / "android" / "app" / "src" / "main" / "assets"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ASSETS / "sign_model.tflite"), help="telefondaki model")
ap.add_argument("--data", default=str(ROOT / "data"), help="keypoints/ ve 'archive (1)/' klasorunun yeri")
a = ap.parse_args()

it = tf.lite.Interpreter(model_path=a.model, num_threads=4)
it.allocate_tensors()
inp, outp = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

data = Path(a.data)
out = bytearray()
n = correct = 0
for name, lab in csv.reader(open(data / "archive (1)" / "test_labels.csv")):
    f = data / "keypoints" / "test" / f"{name}.npz"
    if not f.exists():
        continue
    if n >= N:
        break
    d = dict(np.load(f))
    it.set_tensor(inp, to_vec(*fix_length(*normalize(d)))[None])
    it.invoke()
    pred = int(it.get_tensor(outp)[0][:226].argmax())  # 227. cikti: tek bir isaret degil
    T = len(d["hands"])
    out += struct.pack("<iii", T, int(lab), pred)
    out += np.concatenate([
        d["hands"][..., :2].reshape(T, -1), d["pose"][..., :2].reshape(T, -1),
        d["hand_ok"].astype(np.float32), d["pose_ok"].astype(np.float32)[:, None]], axis=1).astype("<f4").tobytes()
    n += 1
    correct += pred == int(lab)
(ASSETS / "selftest.bin").write_bytes(bytes(out))
print(n, "ornek,", round(len(out) / 1e6, 2), "MB, python dogrulugu", correct / n)
