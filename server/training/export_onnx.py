"""Exporta los 4 modelos Keras a un unico grafo ONNX con backbone compartido.

Uso (dev-only, necesita tensorflow==2.17 / keras==3.5 / tf2onnx; Python 3.11):
    python training/export_onnx.py

Los 4 modelos usan MobileNetV2 congelado, asi que se verifica que los pesos del
backbone sean identicos y se exporta un solo backbone + 4 cabezas (4 salidas).
Genera: models/ingredientes.onnx y models/labels.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
import tf2onnx

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = {
    "v1": ("modeloEntrenado-v1", "dataset-v1.csv"),
    "v2": ("modeloEntrenado-v2", "dataset-v2.csv"),
    "f": ("modeloEntrenado-f", "dataset-f.csv"),
    "carnes": ("modeloEntrenadoCarnes", "dataset-carnes.csv"),
}


def load(name):
    d = os.path.join(BASE, "models", name)
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    model = keras.saving.deserialize_keras_object(cfg)
    model.load_weights(os.path.join(d, "model.weights.h5"))
    return model


def backbone_of(model):
    return next(l for l in model.layers if l.name.startswith("mobilenetv2"))


def head_layers(model):
    layers = list(model.layers)
    i = next(k for k, l in enumerate(layers) if l.__class__.__name__ == "GlobalAveragePooling2D")
    return layers[i + 1:]


def main():
    models = {k: load(v[0]) for k, v in MODELS.items()}
    ref = backbone_of(models["v1"]).get_weights()
    for k, m in models.items():
        w = backbone_of(m).get_weights()
        diff = max(float(np.abs(a - b).max()) for a, b in zip(ref, w))
        print(f"backbone {k} vs v1: max diff {diff:.3e}")
        if diff > 1e-6:
            sys.exit("Los backbones difieren: usar un ONNX por modelo.")

    inp = keras.Input((224, 224, 3))
    feat = keras.layers.GlobalAveragePooling2D()(backbone_of(models["v1"])(inp))
    outs = []
    for k, m in models.items():
        x = feat
        for layer in head_layers(m):
            layer.name = f"{k}_{layer.name}"  # nombres unicos entre cabezas
            x = layer(x, training=False) if "Dropout" in layer.__class__.__name__ or "BatchNorm" in layer.__class__.__name__ else layer(x)
        outs.append(x)
    combo = keras.Model(inp, outs)

    # Paridad contra cada modelo original
    rng = np.random.default_rng(0)
    xs = rng.random((4, 224, 224, 3), dtype=np.float32)
    for (k, m), o in zip(models.items(), combo.predict(xs, verbose=0)):
        d = float(np.abs(m.predict(xs, verbose=0) - o).max())
        print(f"paridad keras {k}: {d:.3e}")

    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)
    out_path = os.path.join(BASE, "models", "ingredientes.onnx")
    tf2onnx.convert.from_keras(combo, input_signature=spec, opset=13, output_path=out_path)
    print("onnx:", out_path, round(os.path.getsize(out_path) / 1e6, 2), "MB")

    labels = {k: list(pd.read_csv(os.path.join(BASE, "datasets", v[1])).columns[1:]) for k, v in MODELS.items()}
    with open(os.path.join(BASE, "models", "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
