from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import MutableMapping

EXPECTED_TINYGRAD_COMMIT = "783042d2167e8d0fe74a919339f9f28e6b8d22d5"

BACKEND_ALIASES: dict[str, str] = {
  "CPU": "CPU",
  "NVIDIA": "NV",
  "NV": "NV",
  "CUDA": "CUDA",
  "AMD": "AMD",
  "METAL": "METAL",
  "OPENCL": "CL",
  "CL": "CL",
  "WEBGPU": "WEBGPU",
  "QCOM": "QCOM",
}


def resolve_dev(choice: str = "AUTO", custom_dev: str = "", environ: MutableMapping[str, str] | None = None) -> str | None:
  """Resolve a friendly course backend to tinygrad's process-scoped ``DEV`` value."""
  env = os.environ if environ is None else environ
  normalized = choice.strip().upper()
  if normalized == "AUTO":
    return env.get("DEV", "").strip() or None
  if normalized == "CUSTOM":
    if not (target := custom_dev.strip()):
      raise ValueError("CUSTOM requires a non-empty custom_dev, for example CPU:LLVM")
    return target
  if normalized in BACKEND_ALIASES:
    return BACKEND_ALIASES[normalized]
  raise ValueError(f"Unknown backend {choice!r}. Choose AUTO, {', '.join(BACKEND_ALIASES)}, or CUSTOM.")


def configure_backend(choice: str = "AUTO", custom_dev: str = "", environ: MutableMapping[str, str] | None = None) -> str | None:
  """Set ``DEV`` before tinygrad import and reject unsafe in-process device changes."""
  env = os.environ if environ is None else environ
  target = resolve_dev(choice, custom_dev, env)
  if "tinygrad" in sys.modules:
    from tinygrad import Device
    canonical_target = Device.canonicalize(target) if target else Device.canonicalize(Device.DEFAULT)
    canonical_current = Device.canonicalize(Device.DEFAULT)
    if canonical_target != canonical_current:
      raise RuntimeError(
        f"tinygrad is already using {Device.DEFAULT}; restart the kernel before changing to {target or 'AUTO'}"
      )
    return target
  if target is not None:
    env["DEV"] = target
  return target


def verify_tinygrad_revision(source_dir: str | Path) -> str | None:
  """Require the course's pinned revision when the source checkout has Git metadata."""
  source = Path(source_dir)
  try:
    commit = subprocess.check_output(
      ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
    ).strip()
  except (FileNotFoundError, subprocess.CalledProcessError):
    return None
  if commit != EXPECTED_TINYGRAD_COMMIT:
    raise RuntimeError(
      f"course expects tinygrad {EXPECTED_TINYGRAD_COMMIT}, found {commit}; restore the pinned checkout before continuing"
    )
  return commit


@dataclass(frozen=True)
class BackendReport:
  requested: str | None
  canonical: str
  scalar_loss: float
  transpose_shape: tuple[int, ...]

  def to_dict(self) -> dict[str, object]: return asdict(self)


def run_backend_preflight(requested: str | None = None) -> BackendReport:
  """Exercise the operations used by the course on the already-selected backend."""
  from tinygrad import Context, Device, Tensor, TinyJit, nn
  from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save

  Tensor.manual_seed(7)
  class SmokeNet:
    def __init__(self):
      self.conv, self.output = nn.Conv2d(1, 2, 3, padding=1), nn.Linear(2 * 4 * 4, 3)
    def __call__(self, x: Tensor) -> Tensor:
      return self.output(self.conv(x).relu().max_pool2d(2).flatten(1))

  model = SmokeNet()
  optimizer = nn.optim.Adam(nn.state.get_parameters(model), lr=1e-3)
  images = Tensor.randn(8, 1, 8, 8)
  labels = Tensor([0, 1, 2, 0, 1, 2, 0, 1])

  @TinyJit
  @Context(TRAINING=1)
  def train_step(data: Tensor, targets: Tensor) -> Tensor:
    samples = Tensor.randint(4, high=data.shape[0])
    optimizer.zero_grad()
    loss = model(data[samples]).sparse_categorical_crossentropy(targets[samples]).backward()
    return loss.realize(*optimizer.schedule_step())

  scalar = train_step(images, labels)
  train_step(images, labels)
  scalar = train_step(images, labels)
  if any(param.grad is None for param in optimizer.params):
    raise RuntimeError("backend produced no gradients for the jitted convolution smoke test")
  scalar.realize()

  conv = nn.ConvTranspose2d(2, 1, 2, stride=2)
  opt = nn.optim.SGD(nn.state.get_parameters(conv), lr=1e-3)
  image = Tensor.randn(2, 2, 4, 4)
  with Context(TRAINING=1):
    opt.zero_grad()
    out = conv(image)
    loss = out.square().mean().backward()
    opt.step()
  out.realize()

  with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
    safe_save(get_state_dict(model), checkpoint.name)
    restored = SmokeNet()
    load_state_dict(restored, safe_load(checkpoint.name), verbose=False)
    restored(images[:1]).realize()
  return BackendReport(requested=requested, canonical=Device.DEFAULT, scalar_loss=scalar.item(), transpose_shape=out.shape)
