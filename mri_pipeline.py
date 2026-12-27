"""The steps between an MRI scan and a tumor class, shared by the notebook demo and evaluate.py.

scan -> skull removed by the U-Net -> cropped, resized, CLAHE -> three classifiers -> mean of their probabilities
"""
from __future__ import annotations

import io
import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import tensorflow as tf
from keras.src.saving.saving_lib import H5IOStore
from PIL import Image
from tensorflow.keras import layers, models

# In alphabetical order, because flow_from_directory numbers the training folders that way
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASSIFIERS = ("DenseNet121", "InceptionV3", "VGG16")
VIEWS = ("axial", "coronal", "sagittal")


def decode(data: np.ndarray) -> np.ndarray | None:
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def read_scan(path: str | Path) -> np.ndarray:
    """A scan as a grey image."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such scan: {path}")
    # cv2.imread cannot open paths with special characters on Windows
    scan = decode(np.fromfile(path, np.uint8))
    if scan is None:
        raise ValueError(f"not a readable image: {path}")
    return scan


def list_scans(dataset: str | Path, split: str) -> list[str]:
    """'class/file' for each scan of a split, without the ones that trained the U-Net."""
    dataset = Path(dataset)
    unet_scans = {name for view in VIEWS for name in os.listdir(dataset / "MRI_brain_segment" / view)}
    return [f"{c}/{name}" for c in CLASS_NAMES
            for name in sorted(os.listdir(dataset / "MRI_data" / split / c)) if name not in unet_scans]


def build_unet(size: int = 256) -> tf.keras.Model:
    """The network from notebooks/01_skull_stripping.ipynb."""
    def block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        return x

    x = inputs = layers.Input((size, size, 1))
    skips = []
    for filters in (32, 64, 128, 256):
        x = block(x, filters)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = block(x, 512)
    for filters, skip in zip((256, 128, 64, 32), reversed(skips)):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = block(layers.concatenate([x, skip]), filters)
    return models.Model(inputs, layers.Conv2D(1, 1, activation="sigmoid")(x))


def load_skull_stripper(path: str | Path) -> tf.keras.Model:
    """The U-Net. Keras 3 saved it and the classifiers need Keras 2, so only the weights are read from the file."""
    model = build_unet()
    with zipfile.ZipFile(path) as archive:
        weights = h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r")["layers"]
    counts = {"conv2d": 0, "conv2d_transpose": 0}
    for layer in model.layers:
        if not layer.weights:
            continue
        kind = "conv2d_transpose" if isinstance(layer, layers.Conv2DTranspose) else "conv2d"
        stored = weights[f"{kind}_{counts[kind]}" if counts[kind] else kind]["vars"]
        layer.set_weights([stored["0"][()], stored["1"][()]])
        counts[kind] += 1
    return model


def load_classifier(path: str | Path) -> tf.keras.Model:
    """A classifier, loaded so that it works on Windows and does not take minutes.

    On Windows, Keras 2.15 looks for 'layers\\conv' in files from Colab that hold 'layers/conv'. It also reads
    the weights from inside the archive, which takes many times longer than from an unpacked file.
    """
    original = H5IOStore.get
    H5IOStore.get = lambda self, name: original(self, name) or original(self, name.replace("\\", "/"))
    try:
        with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as folder:
            model = models.model_from_json(archive.read("config.json").decode())
            model.load_weights(archive.extract("model.weights.h5", folder))
            return model
    finally:
        H5IOStore.get = original


def load_classifiers(folder: str | Path) -> dict[str, tf.keras.Model]:
    return {name: load_classifier(Path(folder) / f"{name}_finetuned.keras") for name in CLASSIFIERS}


def preprocess(scans: list[np.ndarray], skull_stripper) -> list[np.ndarray]:
    """What the classifiers were trained on: the same steps as notebooks/02_preprocessing.ipynb."""
    resized = [cv2.resize(scan, (256, 256)) for scan in scans]
    masks = skull_stripper.predict(np.stack(resized)[..., None] / 255.0, batch_size=16, verbose=0)[..., 0]
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4))
    images = []
    for scan, mask in zip(resized, masks):
        brain = cv2.bitwise_and(scan, scan, mask=(mask > 0.5).astype(np.uint8))
        crop = int(256 * 0.85)
        start = (256 - crop) // 2
        images.append(clahe.apply(cv2.resize(brain[start:start + crop, start:start + crop], (224, 224))))
    return images


def to_jpg(image: np.ndarray) -> np.ndarray:
    """The preprocessed scans were saved as JPG before training, which changes the pixels a little."""
    return cv2.imencode(".jpg", image)[1]


def classify(images: list[np.ndarray], classifiers: dict, batch_size: int = 32) -> dict[str, np.ndarray]:
    """Class probabilities per classifier. Each one gets the image size it was trained with."""
    results = {}
    for name, model in classifiers.items():
        height, width = model.input_shape[1:3]
        batches = []
        for i in range(0, len(images), batch_size):
            batch = [Image.fromarray(image).convert("RGB").resize((width, height), Image.NEAREST)
                     for image in images[i:i + batch_size]]
            batches.append(model.predict(np.stack([np.asarray(b, "float32") for b in batch]) / 255.0, verbose=0))
        results[name] = np.concatenate(batches)
    return results


def ensemble(probabilities: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean(list(probabilities.values()), axis=0)


def predict_scan(path: str | Path, skull_stripper, classifiers: dict) -> tuple[str, dict[str, float]]:
    """The class of one raw scan, and the ensemble's probability for each class."""
    image = preprocess([read_scan(path)], skull_stripper)[0]
    # Without the JPG step, the answer can differ from evaluate.py for scans that are a close call
    probabilities = ensemble(classify([decode(to_jpg(image))], classifiers))[0]
    return CLASS_NAMES[int(probabilities.argmax())], dict(zip(CLASS_NAMES, probabilities.tolist()))
