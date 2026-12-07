"""Deteccion de ingredientes con ONNX Runtime (MobileNetV2 compartido + 4 cabezas)."""
import json
import os
import threading

import numpy as np
from PIL import Image, ImageOps

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# Umbral por cabeza: verduras v1, verduras v2, frutas, carnes
THRESHOLDS = {"v1": 0.6, "v2": 0.85, "f": 0.7, "carnes": 0.33}
ORDER = ["v1", "v2", "f", "carnes"]

_lock = threading.Lock()
_state = {}


def _load():
    with _lock:
        if _state:
            return _state
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        _state["session"] = ort.InferenceSession(
            os.path.join(MODELS_DIR, "ingredientes.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        with open(os.path.join(MODELS_DIR, "labels.json"), encoding="utf-8") as f:
            _state["labels"] = json.load(f)
        _state["input"] = _state["session"].get_inputs()[0].name
        return _state


def preprocess_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    return (np.asarray(image, dtype=np.float32) / 255.0)[None, ...]


def get_ingredients_from_image(image):
    state = _load()
    outputs = state["session"].run(None, {state["input"]: preprocess_image(image)})
    found = []
    for key, probs in zip(ORDER, outputs):
        labels = state["labels"][key]
        found += [labels[i] for i, p in enumerate(probs[0]) if p > THRESHOLDS[key]]
    return found
