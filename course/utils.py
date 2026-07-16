from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


@dataclass(frozen=True)
class MNISTPartitions:
  ae_train: np.ndarray
  ae_val: np.ndarray
  head_train: np.ndarray
  head_val: np.ndarray


def build_mnist_partitions(labels: Sequence[int] | np.ndarray, seed: int = 7, head_train_per_class: int = 24,
                           head_val_per_class: int = 6, ae_val_per_class: int = 500) -> MNISTPartitions:
  """Build deterministic balanced downstream splits without leaking validation images into AE training."""
  y = np.asarray(labels)
  rng = np.random.default_rng(seed)
  ae_train, ae_val, head_train, head_val = [], [], [], []
  for digit in range(10):
    indices = np.flatnonzero(y == digit).copy()
    required = head_train_per_class + head_val_per_class + ae_val_per_class
    if len(indices) < required:
      raise ValueError(f"class {digit} has {len(indices)} examples, fewer than required {required}")
    rng.shuffle(indices)
    h_train = indices[:head_train_per_class]
    h_val = indices[head_train_per_class:head_train_per_class + head_val_per_class]
    val_start = head_train_per_class + head_val_per_class
    a_val = indices[val_start:val_start + ae_val_per_class]
    excluded = np.concatenate((h_val, a_val))
    a_train = indices[~np.isin(indices, excluded)]
    head_train.append(h_train)
    head_val.append(h_val)
    ae_val.append(a_val)
    ae_train.append(a_train)
  # Interleave the balanced splits by class. Prefix-based QUICK evaluation and
  # image galleries then cover every digit instead of only the first class.
  def interleave(groups: list[np.ndarray]) -> np.ndarray:
    return np.stack(groups, axis=1).reshape(-1).astype(np.int32)

  return MNISTPartitions(
    ae_train=np.concatenate(ae_train).astype(np.int32),
    ae_val=interleave(ae_val),
    head_train=interleave(head_train),
    head_val=interleave(head_val),
  )


def normalize_u8(images: np.ndarray) -> np.ndarray:
  arr = np.asarray(images)
  if arr.dtype != np.uint8: raise TypeError(f"expected uint8 images, got {arr.dtype}")
  return arr.astype(np.float32) / 255.0


def count_parameters(model: object) -> int:
  from tinygrad import nn
  return sum(t.numel() for t in nn.state.get_parameters(model))


def _as_images(values: object) -> np.ndarray:
  if hasattr(values, "numpy"): values = values.numpy()
  arr = np.asarray(values)
  if arr.ndim == 4 and arr.shape[1] == 1: arr = arr[:, 0]
  if arr.ndim != 3: raise ValueError(f"expected [N,H,W] or [N,1,H,W], got {arr.shape}")
  return arr


def plot_images(images: object, labels: Sequence[int] | np.ndarray | None = None, n: int = 10, title: str = "MNIST") -> Figure:
  arr = _as_images(images)[:n]
  fig, axes = plt.subplots(1, len(arr), figsize=(1.45 * len(arr), 1.8), squeeze=False)
  for i, (axis, image) in enumerate(zip(axes[0], arr)):
    axis.imshow(image, cmap="gray", vmin=0, vmax=1 if image.max() <= 1 else 255)
    axis.axis("off")
    if labels is not None: axis.set_title(str(np.asarray(labels)[i]), fontsize=9)
  fig.suptitle(title)
  fig.tight_layout()
  return fig


def plot_reconstructions(clean: object, reconstructed: object, noisy: object | None = None, n: int = 10) -> Figure:
  rows = [("target", _as_images(clean)[:n])]
  if noisy is not None: rows.append(("input", _as_images(noisy)[:n]))
  rows.append(("output", _as_images(reconstructed)[:n]))
  fig, axes = plt.subplots(len(rows), n, figsize=(1.25 * n, 1.35 * len(rows)), squeeze=False)
  for r, (label, images) in enumerate(rows):
    axes[r, 0].set_ylabel(label)
    for axis, image in zip(axes[r], images):
      axis.imshow(image, cmap="gray", vmin=0, vmax=1)
      axis.set_xticks([]); axis.set_yticks([])
  fig.tight_layout()
  return fig


def plot_history(histories: Mapping[str, Iterable[float]], title: str = "Training history", ylabel: str = "loss") -> Figure:
  fig, axis = plt.subplots(figsize=(7.2, 4.0))
  for label, values in histories.items(): axis.plot(list(values), label=label)
  axis.set(title=title, xlabel="checkpoint", ylabel=ylabel)
  axis.grid(alpha=0.25)
  axis.legend()
  fig.tight_layout()
  return fig
