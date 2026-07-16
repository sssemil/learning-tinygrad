# MNIST Autoencoders with tinygrad

A formula-forward, backend-portable workshop that grows from a scalar gradient to MLP and convolutional autoencoders, denoising, and 300-label transfer learning.

The public course site will be available at <https://sssemil.github.io/learning-tinygrad/> after GitHub Pages is enabled with **GitHub Actions** as its source.

## Start

```bash
git submodule update --init --recursive
uv sync
uv run python scripts/check_backend.py --device CPU
uv run jupyter lab notebooks/mnist_autoencoders_tinygrad.ipynb
```

When cloning from scratch, `git clone --recurse-submodules git@github.com:sssemil/learning-tinygrad.git` performs the first step automatically.

The first notebook cell selects the backend before tinygrad is imported. Friendly choices are `AUTO`, `CPU`, `NVIDIA`, `CUDA`, `AMD`, `METAL`, `OPENCL`, `WEBGPU`, `QCOM`, and `CUSTOM`. `NVIDIA` maps to tinygrad's recommended `NV` backend; `CUDA` selects its separate CUDA runtime.

To check another backend in a clean process:

```bash
uv run python scripts/check_backend.py --device NVIDIA
uv run python scripts/check_backend.py --device CUDA
uv run python scripts/check_backend.py --device CUSTOM --custom-dev CPU:LLVM
```

The preflight covers the course's jitted Adam, random indexing, convolution, pooling, classification-loss, transposed-convolution, and checkpoint paths. Hardware/runtime availability still differs by machine; execute the solution notebook in `QUICK` mode for the definitive local check.

If you change the backend cell after running the notebook, restart the kernel. Device selection is process-scoped.

## Course map

1. [Training foundations](lessons/0001-training-foundations.html)
2. [The first autoencoder](lessons/0002-first-autoencoder.html)
3. [Diagnostics and denoising](lessons/0003-diagnostics-and-denoising.html)
4. [Convolutions and transfer](lessons/0004-convolutions-and-transfer.html)

Use [the student notebook](notebooks/mnist_autoencoders_tinygrad.ipynb) for exercises and [the solution notebook](notebooks/mnist_autoencoders_tinygrad_solution.ipynb) when checking work. The solution notebook is the generated source of truth.

## Validation

```bash
uv run pytest
COURSE_FAST=1 DEV=CPU uv run jupyter nbconvert --to notebook --execute \
  notebooks/mnist_autoencoders_tinygrad_solution.ipynb \
  --output-dir notebooks/executed --ExecutePreprocessor.timeout=900
```

Generated checkpoints, plots, metrics, and executed notebooks are written to ignored directories.

## Publishing

The Pages workflow renders both notebooks to HTML and publishes them with the lessons and reference sheets whenever `main` changes. After making the repository public, open **Settings → Pages** and select **GitHub Actions** under “Build and deployment.” Then run the workflow manually or push to `main`.

## License

Released under the [MIT License](LICENSE).
