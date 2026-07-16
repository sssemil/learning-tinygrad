#!/usr/bin/env python3
"""Generate matching student and solution notebooks from one structured source."""
from __future__ import annotations

import hashlib
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def clean(source: str) -> str: return dedent(source).strip("\n")


_cell_number = 0


def stable_cell_id(kind: str, source: str) -> str:
  global _cell_number
  _cell_number += 1
  return hashlib.sha256(f"{_cell_number}:{kind}:{source}".encode()).hexdigest()[:16]


def md(source: str, **metadata):
  source = clean(source)
  cell = nbf.v4.new_markdown_cell(source, id=stable_cell_id("markdown", source))
  cell.metadata.update(metadata)
  return cell


def code(source: str, **metadata):
  source = clean(source)
  cell = nbf.v4.new_code_cell(source, id=stable_cell_id("code", source))
  cell.metadata.update(metadata)
  return cell


student_cells, solution_cells = [], []


def both(cell):
  student_cells.append(cell)
  solution_cells.append(nbf.from_dict(cell))


def exercise(exercise_id: str, prompt: str, student_source: str, solution_source: str, hint: str):
  both(md(f"""
  <div class="exercise">

  **Exercise {exercise_id}.** {prompt}

  <details><summary>Hint</summary>{hint}</details>

  </div>
  """))
  student_cells.append(code(student_source, exercise_id=exercise_id, tags=["exercise", "student-todo"]))
  solution_cells.append(code(solution_source, exercise_id=exercise_id, tags=["exercise", "solution"]))


both(md(r"""
# Learn tinygrad by Training MNIST Autoencoders

This workshop teaches two things together:

1. how neural networks, autoencoders, denoising, convolutions, and transfer learning work; and
2. how tinygrad turns ordinary Python and lazy tensor expressions into gradients and device kernels.

The notebook is designed for several sittings. Each module ends with a checkpoint and retrieval questions.

**Companion lessons:**
[tinygrad foundations](https://sssemil.github.io/learning-tinygrad/lessons/0001-training-foundations.html) ·
[first autoencoder](https://sssemil.github.io/learning-tinygrad/lessons/0002-first-autoencoder.html) ·
[diagnostics and denoising](https://sssemil.github.io/learning-tinygrad/lessons/0003-diagnostics-and-denoising.html) ·
[convolutions and transfer](https://sssemil.github.io/learning-tinygrad/lessons/0004-convolutions-and-transfer.html)

> Ask the agent whenever a tensor shape, equation, or tinygrad behavior is unclear. Explaining the exact point of confusion is part of the exercise.
"""))

both(md(r"""
## 0 · Prepare the environment

This notebook runs from a local clone, GitHub Codespaces, or Google Colab.

- **Local / Codespaces:** the setup cell finds the repository you already opened.
- **Colab:** the first run clones the public repository and pinned tinygrad submodule into temporary `/content` storage. Colab deletes that virtual machine after inactivity, so download anything you want to keep.

The setup cell uses only Python's standard library. It deliberately runs before tinygrad is imported so backend selection remains process-scoped and predictable.
"""))

both(code(r"""
import importlib.util, os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/sssemil/learning-tinygrad.git"
COLAB_ROOT = Path("/content/learning-tinygrad")
COURSE_COMPATIBILITY = "2026-07-colab-1"
try:
  IN_COLAB = importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
  IN_COLAB = False

def is_course_root(path: Path) -> bool:
  return (path / "course").is_dir() and (path / "scripts" / "build_notebooks.py").is_file()

def find_course_root(start: Path) -> Path | None:
  start = start.resolve()
  return next((candidate for candidate in (start, *start.parents) if is_course_root(candidate)), None)

ROOT = find_course_root(Path.cwd())
if ROOT is None and IN_COLAB:
  if COLAB_ROOT.exists() and not is_course_root(COLAB_ROOT):
    raise RuntimeError(f"{COLAB_ROOT} exists but is not a valid course checkout; restart the runtime or move that directory")
  if not COLAB_ROOT.exists():
    subprocess.run(["git", "clone", "--recurse-submodules", REPO_URL, str(COLAB_ROOT)], check=True)
  ROOT = COLAB_ROOT

if ROOT is None:
  raise RuntimeError("course repository not found; clone it first or open this notebook through the course's Colab link")
found_compatibility = (ROOT / ".course-version").read_text().strip() if (ROOT / ".course-version").is_file() else "missing"
if found_compatibility != COURSE_COMPATIBILITY:
  raise RuntimeError(
    f"notebook expects course {COURSE_COMPATIBILITY}, but {ROOT} contains {found_compatibility}; "
    "restart the Colab runtime or update your local checkout"
  )
if sys.version_info < (3, 11):
  raise RuntimeError(f"Python 3.11 or newer is required, found {sys.version.split()[0]}")
if not (ROOT / "tinygrad" / "tinygrad" / "__init__.py").is_file():
  subprocess.run(["git", "-C", str(ROOT), "submodule", "update", "--init", "--recursive"], check=True)

for source in (ROOT, ROOT / "tinygrad"):
  if str(source) not in sys.path: sys.path.insert(0, str(source))
os.chdir(ROOT)
if "_COURSE_HOST_RUN_MODE" not in globals(): _COURSE_HOST_RUN_MODE = os.environ.get("COURSE_RUN_MODE")
print(f"course_root={ROOT} environment={'COLAB' if IN_COLAB else 'LOCAL_OR_CODESPACES'}")
"""))

both(md(r"""
## 0.1 · Select a tinygrad backend and run profile

tinygrad chooses a device for the whole Python process. Edit `BACKEND` below **before importing tinygrad**.

- `AUTO` uses an existing `DEV` value or tinygrad's detection.
- `NVIDIA` selects tinygrad's direct `NV` backend; `CUDA` selects its separate CUDA runtime.
- `CUSTOM` accepts full targets such as `CPU:LLVM` or `NV:CUDA:sm_89`.
- `RUN_MODE="FULL"` performs the meaningful course experiments; `QUICK` is only a short mechanical smoke test.

In Colab, choose **Runtime → Change runtime type → GPU** before running this cell if you want NVIDIA acceleration. TPU is not a tinygrad backend used by this course. `AUTO` also works in a standard CPU runtime.

If you change this cell after running it, restart the kernel. A failed choice is never silently replaced with CPU.
"""))

both(code(r"""
# @title Backend and run profile
BACKEND = "AUTO"  # @param ["AUTO", "CPU", "NVIDIA", "CUDA", "AMD", "METAL", "OPENCL", "WEBGPU", "QCOM", "CUSTOM"]
CUSTOM_DEV = ""  # @param {type:"string"}
RUN_MODE = "FULL"  # @param ["FULL", "QUICK"]
BACKEND = os.getenv("COURSE_BACKEND", BACKEND)
CUSTOM_DEV = os.getenv("COURSE_CUSTOM_DEV", CUSTOM_DEV)
RUN_MODE = (_COURSE_HOST_RUN_MODE or RUN_MODE).upper()
if RUN_MODE not in {"FULL", "QUICK"}: raise ValueError("RUN_MODE must be FULL or QUICK")
os.environ["COURSE_RUN_MODE"] = RUN_MODE

from course.backend import configure_backend, run_backend_preflight, verify_tinygrad_revision
tinygrad_commit = verify_tinygrad_revision(ROOT / "tinygrad")
if tinygrad_commit is None: print("warning: tinygrad Git metadata unavailable; revision could not be verified")
requested_dev = configure_backend(BACKEND, CUSTOM_DEV)
backend_report = run_backend_preflight(requested_dev)
backend_report.to_dict()
"""))

both(code(r"""
import json, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tinygrad import Context, Device, GlobalCounters, Tensor, TinyJit, nn
from tinygrad.nn.datasets import mnist
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save

from course.config import RunConfig
from course.utils import build_mnist_partitions, count_parameters, plot_history, plot_images, plot_reconstructions

cfg = RunConfig.from_environment()
Tensor.manual_seed(cfg.seed)
ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)
print(f"device={Device.DEFAULT} mode={cfg.mode} seed={cfg.seed}")
cfg.to_dict()
"""))

both(md(r"""
# Module 1 · The tinygrad mental model

## 1.1 Tensor → lazy graph → schedule → kernel → buffer

A tinygrad `Tensor` describes data and operations. Expressions are lazy: Python constructs a UOp graph first, and a boundary such as `.realize()`, `.item()`, or `.numpy()` asks tinygrad to schedule and execute it.

This is the central mental model for the whole course:

```text
ordinary Python model
        ↓
Tensor operations / UOp graph
        ↓ realize
scheduler and kernel lowering
        ↓
selected DEV backend and buffers
```

Autograd walks the same graph in reverse and adds gradient operations before realization.
"""))

both(code(r"""
GlobalCounters.reset()
a = Tensor.arange(8).float().reshape(2, 4)
b = (a * 2 + 1).relu().sum(axis=1)
print("shape/dtype/device:", b.shape, b.dtype, b.device)
print("root UOp before realization:", b.uop.op)
print("kernels before realization:", GlobalCounters.kernel_count)
b.realize()
print("kernels after realization:", GlobalCounters.kernel_count)
print("value:", b.numpy())
"""))

both(md(r"""
### What is tinygrad-specific here?

- Models are ordinary classes with `__call__`; there is no required `nn.Module` base class.
- Stateful layers such as `nn.Linear` store parameter tensors. Activations such as `.relu()` are tensor operations.
- `nn.state.get_parameters` recursively discovers tensors in ordinary Python objects.
- The optimizer does not own the forward pass. It only receives parameters, clears gradients, and schedules updates.
- `Context` changes tinygrad behavior for a scope; `TinyJit` captures and replays a fixed-shape tensor program.
"""))

exercise(
  "TG01",
  "For `x=3`, `w=2`, and target `y=1`, derive `L=(wx-y)²`, compute `dL/dw`, then verify it with tinygrad before taking one SGD step.",
  r"""
# TODO: create x, w, and target tensors; compute the loss; call backward; compare w.grad to your derivative.
raise NotImplementedError("Complete TG01")
""",
  r"""
x = Tensor([3.0]).is_param_(False)
w = Tensor([2.0])
target = Tensor([1.0]).is_param_(False)
optimizer = nn.optim.SGD([w], lr=0.1)

with Context(TRAINING=1):
  optimizer.zero_grad()
  prediction = w * x
  scalar_loss = (prediction - target).square().mean()
  scalar_loss.backward()
  manual_gradient = 2 * (2 * 3 - 1) * 3
  print("loss:", scalar_loss.item(), "tinygrad grad:", w.grad.item(), "manual grad:", manual_gradient)
  assert np.isclose(w.grad.item(), manual_gradient)
  before = w.item()
  optimizer.step()
print("SGD update:", before, "->", w.item())
""",
  "Differentiate the outer square first, then multiply by the derivative of `wx-y` with respect to `w`.",
)

exercise(
  "TG02",
  "Implement a tiny two-layer network as an ordinary class. Print the names and shapes found by `get_state_dict`.",
  r"""
class TinyNetwork:
  def __init__(self):
    # TODO: add two nn.Linear layers, 4→8 and 8→2
    ...

  def __call__(self, x: Tensor) -> Tensor:
    # TODO: first layer, ReLU, second layer
    ...

tiny_network = TinyNetwork()
raise NotImplementedError("Complete TG02")
""",
  r"""
class TinyNetwork:
  def __init__(self):
    self.input = nn.Linear(4, 8)
    self.output = nn.Linear(8, 2)

  def __call__(self, x: Tensor) -> Tensor:
    return self.output(self.input(x).relu())

tiny_network = TinyNetwork()
tiny_output = tiny_network(Tensor.randn(3, 4))
print("output:", tiny_output.shape)
for name, value in get_state_dict(tiny_network).items(): print(name, value.shape)
assert tiny_output.shape == (3, 2)
""",
  "Only layers with stored tensors belong in `__init__`; ReLU can remain an operation in `__call__`.",
)

both(code(r"""
print("A tiny DEBUG=2 kernel trace follows:")
with Context(DEBUG=2):
  (Tensor.ones(4, 4) @ Tensor.eye(4)).sum().item()
"""))

both(md(r"""
### Retrieval checkpoint

Without looking back, explain:

1. Why can `b = a + 1` create no kernel immediately?
2. What three jobs belong to the training loop but not to the model's `__call__`?
3. Why must backend selection happen before tinygrad is imported?

<details><summary>Check after answering</summary>Operations are lazy until a realization boundary; the loop clears gradients, backpropagates, and updates parameters; device runtimes and buffers are process-scoped.</details>
"""))

both(md(r"""
## 1.2 MNIST as tensors

The loader returns unsigned-byte images shaped `[N, 1, 28, 28]`. Keep storage compact, then convert sampled batches to float32 and normalize to `[0,1]`. Labels are loaded now but deliberately ignored by the autoencoder.
"""))

both(code(r"""
X_train_u8, Y_train, X_test_u8, Y_test = mnist()
labels_np = Y_train.numpy()
parts = build_mnist_partitions(labels_np, seed=cfg.seed)

print("train images:", X_train_u8.shape, X_train_u8.dtype, X_train_u8.device)
print("train labels:", Y_train.shape, Y_train.dtype)
print({name: len(getattr(parts, name)) for name in ("ae_train", "ae_val", "head_train", "head_val")})

preview = (X_train_u8[:10].float() / 255.0).numpy()
plot_images(preview, labels_np[:10], n=10, title="MNIST: pixels and labels")
plt.show()
"""))

both(md(r"""
# Module 2 · Build the first autoencoder

For encoder `fφ` and decoder `gθ`, minimize

\[
L(θ,φ)=\frac{1}{N}\sum_i\frac{1}{784}\lVert x_i-g_θ(f_φ(x_i))\rVert_2^2.
\]

The target is the input itself, so labels are unnecessary. A 16-number bottleneck forces a lossy representation of 784 pixels. ReLU makes the representation nonlinear; sigmoid matches normalized output pixels to `[0,1]`.
"""))

exercise(
  "AE01",
  "Implement the MLP encoder, decoder, and composed autoencoder. Preserve the `[B,1,28,28]` input shape at the output.",
  r"""
class MLPEncoder:
  def __init__(self, latent_dim: int = 16):
    # TODO: 784→256→64→latent_dim
    ...
  def __call__(self, x: Tensor) -> Tensor: ...

class MLPDecoder:
  def __init__(self, latent_dim: int = 16):
    # TODO: latent_dim→64→256→784
    ...
  def __call__(self, z: Tensor) -> Tensor: ...

class MLPAutoencoder:
  def __init__(self, latent_dim: int = 16): ...
  def __call__(self, x: Tensor) -> Tensor: ...

raise NotImplementedError("Complete AE01")
""",
  r"""
class MLPEncoder:
  def __init__(self, latent_dim: int = 16):
    self.l1, self.l2, self.code = nn.Linear(784, 256), nn.Linear(256, 64), nn.Linear(64, latent_dim)
  def __call__(self, x: Tensor) -> Tensor:
    return self.code(self.l2(self.l1(x.flatten(1)).relu()).relu())

class MLPDecoder:
  def __init__(self, latent_dim: int = 16):
    self.l1, self.l2, self.output = nn.Linear(latent_dim, 64), nn.Linear(64, 256), nn.Linear(256, 784)
  def __call__(self, z: Tensor) -> Tensor:
    return self.output(self.l2(self.l1(z).relu()).relu()).sigmoid().reshape(-1, 1, 28, 28)

class MLPAutoencoder:
  def __init__(self, latent_dim: int = 16): self.encoder, self.decoder = MLPEncoder(latent_dim), MLPDecoder(latent_dim)
  def __call__(self, x: Tensor) -> Tensor: return self.decoder(self.encoder(x))

shape_probe = MLPAutoencoder()(Tensor.zeros(4, 1, 28, 28))
assert shape_probe.shape == (4, 1, 28, 28)
print("shape:", shape_probe.shape, "parameters:", count_parameters(MLPAutoencoder()))
""",
  "Flatten only inside the encoder. The decoder's final sigmoid should be followed by a reshape.",
)

both(code(r"""
def reconstruction_loss(model, images: Tensor, limit: int, noise_std: float = 0.0, noise_seed: int = 101) -> float:
  clean = images[:min(limit, images.shape[0])].float() / 255.0
  if noise_std == 0:
    network_input = clean
  else:
    clean_array = clean.numpy()
    noise = np.random.default_rng(noise_seed).normal(0, noise_std, clean_array.shape).astype(np.float32)
    network_input = Tensor(np.clip(clean_array + noise, 0, 1))
  return (model(network_input) - clean).square().mean().item()


def train_autoencoder(model, train_images: Tensor, val_images: Tensor, steps: int, batch_size: int,
                      lr: float = 1e-3, noise_std: float = 0.0, batch_schedule: np.ndarray | None = None):
  optimizer = nn.optim.Adam(nn.state.get_parameters(model), lr=lr)

  @TinyJit
  @Context(TRAINING=1)
  def random_train_step(data: Tensor) -> Tensor:
    samples = Tensor.randint(batch_size, high=data.shape[0])
    clean = data[samples].float() / 255.0
    network_input = clean if noise_std == 0 else (clean + Tensor.randn(*clean.shape) * noise_std).clip(0, 1)
    optimizer.zero_grad()
    loss = (model(network_input) - clean).square().mean().backward()
    return loss.realize(*optimizer.schedule_step())

  @TinyJit
  @Context(TRAINING=1)
  def scheduled_train_step(data: Tensor, samples: Tensor) -> Tensor:
    clean = data[samples].float() / 255.0
    network_input = clean if noise_std == 0 else (clean + Tensor.randn(*clean.shape) * noise_std).clip(0, 1)
    optimizer.zero_grad()
    loss = (model(network_input) - clean).square().mean().backward()
    return loss.realize(*optimizer.schedule_step())

  history = {"train": [], "validation": []}
  interval = max(1, steps // 10)
  for step in range(steps):
    loss = random_train_step(train_images) if batch_schedule is None else scheduled_train_step(train_images, Tensor(batch_schedule[step]))
    if step == 0 or (step + 1) % interval == 0 or step + 1 == steps:
      history["train"].append(loss.item())
      history["validation"].append(reconstruction_loss(model, val_images, cfg.eval_examples, noise_std=noise_std))
  return optimizer, history


ae_train_images = X_train_u8[Tensor(parts.ae_train)]
ae_val_images = X_train_u8[Tensor(parts.ae_val)]
"""))

both(code(r"""
Tensor.manual_seed(cfg.seed)
mlp = MLPAutoencoder(latent_dim=16)
initial_encoder_state = {name: value.detach().clone().realize() for name, value in get_state_dict(mlp.encoder).items()}
mlp_initial_val = reconstruction_loss(mlp, ae_val_images, cfg.eval_examples)
_, mlp_history = train_autoencoder(mlp, ae_train_images, ae_val_images, cfg.ae_steps, cfg.batch_size)
mlp_final_val = mlp_history["validation"][-1]
print("MLP validation MSE:", mlp_initial_val, "→", mlp_final_val)
plot_history(mlp_history, "MLP autoencoder")
plt.show()

clean_preview = ae_val_images[:10].float() / 255.0
mlp_preview = mlp(clean_preview).realize()
plot_reconstructions(clean_preview.numpy(), mlp_preview.numpy(), n=10)
plt.show()
"""))

both(code(r"""
mlp_checkpoint = ARTIFACTS / "mlp_autoencoder.safetensors"
safe_save(get_state_dict(mlp), str(mlp_checkpoint))
reloaded_mlp = MLPAutoencoder(16)
load_state_dict(reloaded_mlp, safe_load(str(mlp_checkpoint)), verbose=False)
np.testing.assert_allclose(reloaded_mlp(clean_preview).numpy(), mlp_preview.numpy(), atol=1e-5)
print("checkpoint round-trip:", mlp_checkpoint)
"""))

exercise(
  "AE02",
  "Train bottlenecks of size 2, 16, and 64 for the same number of short-run steps. Predict which reconstructs best and which risks learning the least useful compression.",
  r"""
# TODO: train three MLPAutoencoder models with identical data, steps, and optimizer settings.
raise NotImplementedError("Complete AE02")
""",
  r"""
bottleneck_results = {}
sweep_batches = np.random.default_rng(73).integers(
  0, ae_train_images.shape[0], size=(cfg.sweep_steps, cfg.batch_size), dtype=np.int32
)
for latent_dim in (2, 16, 64):
  Tensor.manual_seed(cfg.seed)
  candidate = MLPAutoencoder(latent_dim)
  _, candidate_history = train_autoencoder(
    candidate, ae_train_images, ae_val_images, cfg.sweep_steps, cfg.batch_size, batch_schedule=sweep_batches
  )
  bottleneck_results[str(latent_dim)] = candidate_history["validation"]
plot_history(bottleneck_results, "Bottleneck comparison")
plt.show()
print({size: values[-1] for size, values in bottleneck_results.items()})
""",
  "Hold everything except `latent_dim` fixed. Better reconstruction alone does not prove a better transferable representation.",
)

both(md(r"""
### Tinygrad checkpoint

At this point you have used normal Python model composition, recursive parameter discovery, a jitted optimizer step, lazy loss realization, and a safetensors state dictionary. Locate each of those mechanisms in the code before continuing.
"""))

both(md(r"""
# Module 3 · Diagnose, regularize, and denoise

Before adding architecture, use a repeatable debugging ladder:

1. assert shapes, dtypes, ranges, and finite loss;
2. overfit one small batch;
3. compare training and held-out reconstruction;
4. inspect images, not only scalar loss;
5. change one hyperparameter at a time;
6. measure device execution after JIT warm-up.

A denoising autoencoder changes only the training pair: input is `clip(x+ε,0,1)`, target remains clean `x`.
"""))

exercise(
  "DN01",
  "Train a fresh MLP denoising autoencoder and visualize noisy input, clean target, and reconstruction. Never corrupt the target.",
  r"""
# TODO: create a fresh model and call train_autoencoder with noise_std=0.25.
raise NotImplementedError("Complete DN01")
""",
  r"""
Tensor.manual_seed(cfg.seed + 1)
denoising_mlp = MLPAutoencoder(16)
_, denoise_history = train_autoencoder(
  denoising_mlp, ae_train_images, ae_val_images, cfg.denoise_steps, cfg.batch_size, noise_std=0.25
)
clean = ae_val_images[:10].float() / 255.0
Tensor.manual_seed(99)
noisy = (clean + Tensor.randn(*clean.shape) * 0.25).clip(0, 1).realize()
denoised = denoising_mlp(noisy).realize()
plot_reconstructions(clean.numpy(), denoised.numpy(), noisy=noisy.numpy(), n=10)
plt.show()
""",
  "Pass `noise_std=0.25` to the shared training helper. Its loss already compares model output against `clean`.",
)

both(md(r"""
### Loss and output pairing

- **MSE + sigmoid:** smooth, simple default for normalized pixels.
- **L1 + sigmoid:** less dominated by a few large pixel errors.
- **Binary cross-entropy + sigmoid:** treats normalized pixels like Bernoulli intensities; clamp predictions away from exactly 0 and 1.

Loss choice changes what “good reconstruction” means. Compare both curves and images rather than selecting by familiarity.
"""))

both(code(r"""
fixed = ae_val_images[:cfg.batch_size].float() / 255.0
eager_output = mlp(fixed).realize()
jitted_forward = TinyJit(lambda x: mlp(x).realize())
for _ in range(3): jitted_forward(fixed)
jit_output = jitted_forward(fixed).realize()
np.testing.assert_allclose(eager_output.numpy(), jit_output.numpy(), atol=1e-5)

def synchronized_time(fn, repeats=10):
  start = time.perf_counter()
  for _ in range(repeats): fn(fixed)
  Device[Device.DEFAULT].synchronize()
  return (time.perf_counter() - start) / repeats

print("eager seconds/call:", synchronized_time(lambda x: mlp(x).realize()))
print("jitted seconds/call:", synchronized_time(jitted_forward))
print("Measure on your backend; do not generalize one result to every device.")
"""))

both(md(r"""
# Module 4 · Convolutional structure and 300-label transfer

An MLP gives every output unit a separate connection to every input pixel. A convolution instead shares a small filter over spatial locations. This is an inductive bias: nearby pixels and translated strokes should be processed similarly.

With kernel `K`, stride `S`, padding `P`, and input width `W`:

\[
W_{out}=\left\lfloor\frac{W+2P-K}{S}\right\rfloor+1.
\]

The decoder uses learned transposed convolutions to expand `7→14→28`. A transposed convolution is the gradient-shaped counterpart of convolution, not a literal inverse.
"""))

exercise(
  "CV01",
  "Implement the convolutional encoder and decoder. Verify every intermediate spatial shape and preserve `[B,1,28,28]` at the output.",
  r"""
class ConvEncoder:
  def __init__(self, latent_dim: int = 16): ...
  def __call__(self, x: Tensor) -> Tensor: ...

class ConvDecoder:
  def __init__(self, latent_dim: int = 16): ...
  def __call__(self, z: Tensor) -> Tensor: ...

class ConvAutoencoder:
  def __init__(self, latent_dim: int = 16): ...
  def __call__(self, x: Tensor) -> Tensor: ...

raise NotImplementedError("Complete CV01")
""",
  r"""
class ConvEncoder:
  def __init__(self, latent_dim: int = 16):
    self.c1, self.c2, self.code = nn.Conv2d(1, 8, 3, padding=1), nn.Conv2d(8, 16, 3, padding=1), nn.Linear(16*7*7, latent_dim)
  def __call__(self, x: Tensor) -> Tensor:
    x = self.c1(x).relu().max_pool2d(2)   # 28→14
    x = self.c2(x).relu().max_pool2d(2)   # 14→7
    return self.code(x.flatten(1))

class ConvDecoder:
  def __init__(self, latent_dim: int = 16):
    self.expand = nn.Linear(latent_dim, 16*7*7)
    self.d1, self.d2 = nn.ConvTranspose2d(16, 8, 2, stride=2), nn.ConvTranspose2d(8, 1, 2, stride=2)
  def __call__(self, z: Tensor) -> Tensor:
    x = self.expand(z).relu().reshape(-1, 16, 7, 7)
    return self.d2(self.d1(x).relu()).sigmoid()

class ConvAutoencoder:
  def __init__(self, latent_dim: int = 16): self.encoder, self.decoder = ConvEncoder(latent_dim), ConvDecoder(latent_dim)
  def __call__(self, x: Tensor) -> Tensor: return self.decoder(self.encoder(x))

conv_probe = ConvAutoencoder()(Tensor.zeros(4, 1, 28, 28))
assert conv_probe.shape == (4, 1, 28, 28)
print("MLP parameters:", count_parameters(mlp), "Conv parameters:", count_parameters(ConvAutoencoder()))
""",
  "Two 2×2 pooling operations produce 28→14→7. Mirror them with kernel-2, stride-2 transposed convolutions.",
)

both(code(r"""
Tensor.manual_seed(cfg.seed + 2)
conv_ae = ConvAutoencoder(16)
conv_initial_val = reconstruction_loss(conv_ae, ae_val_images, cfg.eval_examples, noise_std=0.25)
_, conv_history = train_autoencoder(
  conv_ae, ae_train_images, ae_val_images, cfg.conv_steps, cfg.batch_size, noise_std=0.25
)
conv_final_val = conv_history["validation"][-1]
print("Conv denoising validation MSE:", conv_initial_val, "→", conv_final_val)
plot_history(conv_history, "Convolutional denoising autoencoder")
plt.show()
"""))

both(md(r"""
## 4.2 Transfer an encoder when labels are scarce

The autoencoder saw many images but no digit labels. We now reveal only 300 balanced labels: 240 for fitting and 60 for validation. The clean control is the **same encoder initialization before pretraining**, frozen in both cases. Only the representation differs.

To isolate that variable, both heads receive identical initial weights, optimizer settings, labeled examples, and batch schedules.
"""))

both(code(r"""
class ClassifierHead:
  def __init__(self, latent_dim: int = 16): self.output = nn.Linear(latent_dim, 10)
  def __call__(self, z: Tensor) -> Tensor: return self.output(z)


def classifier_accuracy(encoder, head, images: Tensor, labels: Tensor) -> float:
  logits = head(encoder(images).detach())
  return (logits.argmax(axis=1) == labels).mean().item()


def train_frozen_head(encoder, head, images: Tensor, labels: Tensor, batches: np.ndarray):
  optimizer = nn.optim.Adam(nn.state.get_parameters(head), lr=3e-3)
  @TinyJit
  @Context(TRAINING=1)
  def step(x: Tensor, y: Tensor, samples: Tensor) -> Tensor:
    optimizer.zero_grad()
    loss = head(encoder(x[samples]).detach()).sparse_categorical_crossentropy(y[samples]).backward()
    return loss.realize(*optimizer.schedule_step())
  losses = []
  for samples in batches: losses.append(step(images, labels, Tensor(samples)).item())
  return losses


head_train_x = X_train_u8[Tensor(parts.head_train)].float() / 255.0
head_train_y = Y_train[Tensor(parts.head_train)]
head_val_x = X_train_u8[Tensor(parts.head_val)].float() / 255.0
head_val_y = Y_train[Tensor(parts.head_val)]

control_encoder = MLPEncoder(16)
load_state_dict(control_encoder, initial_encoder_state, verbose=False)
pretrained_encoder = mlp.encoder

Tensor.manual_seed(101)
control_head = ClassifierHead(16)
Tensor.manual_seed(101)
pretrained_head = ClassifierHead(16)
for a, b in zip(get_state_dict(control_head).values(), get_state_dict(pretrained_head).values()):
  np.testing.assert_allclose(a.numpy(), b.numpy())

rng = np.random.default_rng(23)
batch_schedule = rng.integers(0, len(parts.head_train), size=(cfg.head_steps, min(128, cfg.batch_size)), dtype=np.int32)
control_losses = train_frozen_head(control_encoder, control_head, head_train_x, head_train_y, batch_schedule)
pretrained_losses = train_frozen_head(pretrained_encoder, pretrained_head, head_train_x, head_train_y, batch_schedule)

control_val = classifier_accuracy(control_encoder, control_head, head_val_x, head_val_y)
pretrained_val = classifier_accuracy(pretrained_encoder, pretrained_head, head_val_x, head_val_y)
print("validation accuracy — initial encoder:", control_val, "pretrained encoder:", pretrained_val)
"""))

exercise(
  "TR01",
  "Before using the official test set, state the hypothesis, controlled variables, and result that would support useful pretraining.",
  r"""
# TODO: write the hypothesis and controls as comments, then compute both final test accuracies exactly once.
raise NotImplementedError("Complete TR01")
""",
  r"""
# Hypothesis: reconstructing unlabeled digits teaches features that make a linear digit head more data-efficient.
# Controls: same encoder initialization/architecture, frozen encoders, identical heads, labels, batches, optimizer, and steps.
test_x = X_test_u8.float() / 255.0
control_test = classifier_accuracy(control_encoder, control_head, test_x, Y_test)
pretrained_test = classifier_accuracy(pretrained_encoder, pretrained_head, test_x, Y_test)
print("test accuracy — initial encoder:", control_test, "pretrained encoder:", pretrained_test)
""",
  "Useful pretraining should improve held-out accuracy under an otherwise identical head-training experiment.",
)

both(md(r"""
## Ordinary AE versus VAE

A standard autoencoder learns codes that reconstruct its inputs, but it does not force those codes to follow a known distribution. Sampling a random vector therefore need not produce a meaningful digit. A VAE adds a distributional latent objective—commonly a KL term—and a reparameterized sampling path. That is why “decoder as generator” needs more qualification than merely drawing random numbers.
"""))

both(code(r"""
metrics = {
  "backend": backend_report.to_dict(),
  "config": cfg.to_dict(),
  "tinygrad_commit": tinygrad_commit or "unavailable",
  "mlp_initial_val_mse": mlp_initial_val,
  "mlp_final_val_mse": mlp_final_val,
  "conv_initial_val_mse": conv_initial_val,
  "conv_final_val_mse": conv_final_val,
  "control_val_accuracy": control_val,
  "pretrained_val_accuracy": pretrained_val,
  "control_test_accuracy": control_test,
  "pretrained_test_accuracy": pretrained_test,
}

if cfg.mode == "FULL":
  assert mlp_final_val <= 0.04, metrics
  assert pretrained_test >= 0.65, metrics
  assert pretrained_test - control_test >= 0.20, metrics
  assert conv_final_val <= conv_initial_val * 0.80, metrics

(ARTIFACTS / "run_metrics.json").write_text(json.dumps(metrics, indent=2))
metrics
"""))

both(md(r"""
# Exit ticket

Answer from memory before opening the reference sheets:

1. Trace one batch from `uchar` storage through normalization, forward pass, loss, backward graph, optimizer schedule, and device realization.
2. Why does a large bottleneck reduce reconstruction loss without necessarily improving transfer?
3. Why is noisy input paired with a clean target?
4. What did the frozen-initial-encoder control isolate?
5. What changes on CPU versus NV, CUDA, or AMD—and what deliberately stays identical?
6. Why can a plain autoencoder decoder not safely turn arbitrary Gaussian samples into digits?

If you can explain these precisely and modify one experiment without breaking its controls, record that evidence with the agent. Merely running every cell is not yet a learning record.

**Next:** inspect tinygrad's local `tinygrad/nn/optim.py`, `tinygrad/nn/state.py`, and `examples/beautiful_mnist.py`, then explain where the notebook mirrors those implementations.
"""))


def notebook(cells, title: str):
  nb = nbf.v4.new_notebook(cells=cells)
  nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "course": {"title": title, "tinygrad_commit": "783042d2167e8d0fe74a919339f9f28e6b8d22d5"},
  })
  return nb


def main() -> None:
  NOTEBOOKS.mkdir(exist_ok=True)
  student = notebook(student_cells, "Learn tinygrad with MNIST Autoencoders — Student")
  solution = notebook(solution_cells, "Learn tinygrad with MNIST Autoencoders — Solution")
  nbf.write(student, NOTEBOOKS / "mnist_autoencoders_tinygrad.ipynb")
  nbf.write(solution, NOTEBOOKS / "mnist_autoencoders_tinygrad_solution.ipynb")
  print(f"wrote {len(student.cells)} cells to each notebook")


if __name__ == "__main__": main()
