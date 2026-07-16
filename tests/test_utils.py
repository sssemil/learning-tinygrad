from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from course.utils import build_mnist_partitions, normalize_u8, plot_history, plot_images, plot_reconstructions


@pytest.fixture
def labels() -> np.ndarray: return np.repeat(np.arange(10), 6000).astype(np.uint8)


def test_partitions_are_balanced_and_deterministic(labels: np.ndarray):
  one, two = build_mnist_partitions(labels), build_mnist_partitions(labels)
  assert np.array_equal(one.ae_train, two.ae_train)
  assert len(one.head_train) == 240 and len(one.head_val) == 60 and len(one.ae_val) == 5000
  assert len(one.ae_train) == 54940
  assert np.array_equal(np.bincount(labels[one.head_train], minlength=10), np.full(10, 24))
  assert np.array_equal(np.bincount(labels[one.head_val], minlength=10), np.full(10, 6))
  assert np.array_equal(labels[one.ae_val[:10]], np.arange(10))
  assert np.ptp(np.bincount(labels[one.ae_val[:128]], minlength=10)) <= 1
  assert np.array_equal(labels[one.head_train[:10]], np.arange(10))
  assert set(one.head_train) <= set(one.ae_train)
  assert not set(one.head_val) & set(one.ae_train)
  assert not set(one.ae_val) & set(one.ae_train)


def test_normalize_u8():
  out = normalize_u8(np.array([0, 127, 255], dtype=np.uint8))
  assert out.dtype == np.float32
  assert np.allclose(out, [0, 127/255, 1])
  with pytest.raises(TypeError): normalize_u8(np.array([0.0], dtype=np.float32))


def test_plot_helpers_return_figures():
  images = np.linspace(0, 1, 4 * 28 * 28, dtype=np.float32).reshape(4, 1, 28, 28)
  assert plot_images(images, n=4).__class__.__name__ == "Figure"
  assert plot_reconstructions(images, images, noisy=images, n=4).__class__.__name__ == "Figure"
  assert plot_history({"train": [1, .5], "val": [1.1, .6]}).__class__.__name__ == "Figure"
