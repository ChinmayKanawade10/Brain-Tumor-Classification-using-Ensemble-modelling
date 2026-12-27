import io
import json
import os
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import mri_pipeline as mri

ROOT = Path(__file__).resolve().parents[1]


def notebook_cell(notebook, containing):
    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    found = ["".join(c["source"]) for c in cells if c["cell_type"] == "code" and containing in "".join(c["source"])]
    assert len(found) == 1
    return found[0]


class HalfMask:
    """Stands in for the U-Net: keeps the left half of each scan."""

    def predict(self, x, **_):
        mask = np.zeros(x.shape, "float32")
        mask[:, :, :128] = 1
        return mask


class Always:
    """Stands in for a classifier that is sure of one class. Remembers the images it got."""

    def __init__(self, index, size=224):
        self.index, self.input_shape, self.seen = index, (None, size, size, 3), None

    def predict(self, x, **_):
        self.seen = x
        return np.eye(4, dtype="float32")[[self.index] * len(x)]


@pytest.fixture
def scan():
    return np.random.default_rng(0).integers(0, 256, (300, 260), np.uint8)


def test_a_sure_classifier_gets_its_own_class_name(tmp_path, scan):
    for name in ("pituitary", "notumor", "glioma", "meningioma"):
        (tmp_path / name).mkdir()
        cv2.imwrite(str(tmp_path / name / "a.png"), scan)
    training_order = ImageDataGenerator().flow_from_directory(str(tmp_path)).class_indices
    for name, index in training_order.items():
        shown, probabilities = mri.predict_scan(tmp_path / name / "a.png", HalfMask(), {"a": Always(index), "b": Always(index)})
        assert shown == name
        assert probabilities[name] == 1


def test_preprocessing_gives_the_pixels_of_the_notebook(scan):
    source = notebook_cell("notebooks/02_preprocessing.ipynb", "def image_processing")
    notebook = {"np": np, "cv2": cv2}
    exec(source[source.index("def image_processing"):], notebook)
    left_half = cv2.resize(scan, (256, 256))
    left_half[:, 128:] = 0
    expected = (notebook["image_processing"](left_half)[..., 0] * 255).astype(np.uint8)
    assert np.array_equal(mri.preprocess([scan], HalfMask())[0], expected)


def test_the_demo_sees_the_same_pixels_as_the_evaluation(tmp_path, scan):
    cv2.imwrite(str(tmp_path / "raw.png"), scan)
    demo, evaluation = Always(0), Always(0)
    mri.predict_scan(tmp_path / "raw.png", HalfMask(), {"model": demo})
    mri.to_jpg(mri.preprocess([scan], HalfMask())[0]).tofile(tmp_path / "saved.jpg")
    mri.classify([mri.read_scan(tmp_path / "saved.jpg")], {"model": evaluation})
    assert np.array_equal(demo.seen, evaluation.seen)


def test_unet_is_the_one_from_the_training_notebook():
    notebook = {"layers": layers, "models": models}
    exec(notebook_cell("notebooks/01_skull_stripping.ipynb", "def unet_model"), notebook)

    def shape(model):
        return [(type(l).__name__, l.output_shape, [tuple(w.shape) for w in l.weights]) for l in model.layers]
    assert shape(mri.build_unet()) == shape(notebook["unet_model"]())


def test_each_classifier_gets_its_own_image_size(scan):
    small, large = Always(0, 224), Always(0, 299)
    mri.classify([scan, scan, scan], {"small": small, "large": large}, batch_size=2)
    assert small.seen.shape == (1, 224, 224, 3)
    assert large.seen.shape == (1, 299, 299, 3)
    assert 0 <= large.seen.min() and 0.9 < large.seen.max() <= 1


def test_classifier_input_is_what_the_training_generator_gives(tmp_path):
    image = cv2.resize(np.random.default_rng(1).integers(0, 256, (30, 30), np.uint8), (224, 224))
    (tmp_path / "glioma").mkdir()
    cv2.imwrite(str(tmp_path / "glioma" / "a.png"), image)
    generator = ImageDataGenerator(rescale=1 / 255).flow_from_directory(str(tmp_path), target_size=(299, 299))
    model = Always(0, 299)
    mri.classify([image], {"model": model})
    np.testing.assert_allclose(model.seen, next(generator)[0], atol=1e-6)


def test_a_model_saved_on_colab_loads_here(tmp_path):
    model = tf.keras.Sequential([layers.Input((4, 4, 3)), layers.Conv2D(2, 3), layers.Flatten(), layers.Dense(4)])
    model.save(tmp_path / "here.keras")
    with zipfile.ZipFile(tmp_path / "here.keras") as old, zipfile.ZipFile(tmp_path / "colab.keras", "w") as new:
        for name in ("metadata.json", "config.json"):
            new.writestr(name, old.read(name))
        buffer = io.BytesIO()
        with h5py.File(io.BytesIO(old.read("model.weights.h5")), "r") as source, h5py.File(buffer, "w") as target:
            def copy(name, item):
                if isinstance(item, h5py.Dataset):
                    target[name.replace("\\", "/")] = item[()]
                else:
                    target.require_group(name.replace("\\", "/"))
            source.visititems(copy)
        new.writestr("model.weights.h5", buffer.getvalue())
    x = np.random.default_rng(0).random((2, 4, 4, 3), "float32")
    for name in ("here.keras", "colab.keras"):
        np.testing.assert_allclose(mri.load_classifier(tmp_path / name).predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-6)


def test_an_unreadable_scan_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.jpg"):
        mri.read_scan(tmp_path / "missing.jpg")
    for content in (b"", b"not an image"):
        (tmp_path / "broken.jpg").write_bytes(content)
        with pytest.raises(ValueError, match="broken.jpg"):
            mri.read_scan(tmp_path / "broken.jpg")


def test_scans_that_trained_the_unet_are_left_out(tmp_path):
    for view in mri.VIEWS:
        os.makedirs(tmp_path / "MRI_brain_segment" / view)
    (tmp_path / "MRI_brain_segment" / "axial" / "used.jpg").touch()
    for name in mri.CLASS_NAMES:
        os.makedirs(tmp_path / "MRI_data" / "Testing" / name)
        (tmp_path / "MRI_data" / "Testing" / name / f"{name}.jpg").touch()
    (tmp_path / "MRI_data" / "Testing" / "glioma" / "used.jpg").touch()
    assert mri.list_scans(tmp_path, "Testing") == [f"{n}/{n}.jpg" for n in mri.CLASS_NAMES]
