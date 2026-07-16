from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def _exercise_ids(path: Path) -> list[str]:
  notebook = nbformat.read(path, as_version=4)
  return [cell.metadata["exercise_id"] for cell in notebook.cells if "exercise_id" in cell.metadata]


def test_student_solution_exercise_parity():
  student = _exercise_ids(ROOT / "notebooks/mnist_autoencoders_tinygrad.ipynb")
  solution = _exercise_ids(ROOT / "notebooks/mnist_autoencoders_tinygrad_solution.ipynb")
  assert student == solution
  assert student == ["TG01", "TG02", "AE01", "AE02", "DN01", "CV01", "TR01"]


def test_solution_has_no_todos():
  notebook = nbformat.read(ROOT / "notebooks/mnist_autoencoders_tinygrad_solution.ipynb", as_version=4)
  sources = "\n".join(cell.source for cell in notebook.cells)
  assert "NotImplementedError" not in sources
  assert "TODO:" not in sources


def test_notebook_generation_is_reproducible():
  paths = [ROOT / "notebooks/mnist_autoencoders_tinygrad.ipynb", ROOT / "notebooks/mnist_autoencoders_tinygrad_solution.ipynb"]
  before = [path.read_bytes() for path in paths]
  subprocess.run([sys.executable, "scripts/build_notebooks.py"], cwd=ROOT, check=True, capture_output=True)
  assert [path.read_bytes() for path in paths] == before
