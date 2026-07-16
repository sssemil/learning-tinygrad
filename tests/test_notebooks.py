from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
STUDENT = ROOT / "notebooks/mnist_autoencoders_tinygrad.ipynb"
SOLUTION = ROOT / "notebooks/mnist_autoencoders_tinygrad_solution.ipynb"


def _exercise_ids(path: Path) -> list[str]:
  notebook = nbformat.read(path, as_version=4)
  return [cell.metadata["exercise_id"] for cell in notebook.cells if "exercise_id" in cell.metadata]


def test_student_solution_exercise_parity():
  student = _exercise_ids(STUDENT)
  solution = _exercise_ids(SOLUTION)
  assert student == solution
  assert student == ["TG01", "TG02", "AE01", "AE02", "DN01", "CV01", "TR01"]


def test_solution_has_no_todos():
  notebook = nbformat.read(SOLUTION, as_version=4)
  sources = "\n".join(cell.source for cell in notebook.cells)
  assert "NotImplementedError" not in sources
  assert "TODO:" not in sources


def test_notebook_generation_is_reproducible():
  paths = [STUDENT, SOLUTION]
  before = [path.read_bytes() for path in paths]
  subprocess.run([sys.executable, "scripts/build_notebooks.py"], cwd=ROOT, check=True, capture_output=True)
  assert [path.read_bytes() for path in paths] == before


def test_bootstrap_precedes_tinygrad_and_is_idempotent():
  for path in (STUDENT, SOLUTION):
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    bootstrap = code_cells[0]
    assert "REPO_URL" in bootstrap and "git\", \"clone" in bootstrap
    assert "from tinygrad" not in bootstrap and "import tinygrad" not in bootstrap
    assert "configure_backend" in code_cells[1]
    assert "version" not in notebook.metadata["language_info"]
  result = subprocess.run(
    [sys.executable, "-c", f"{bootstrap}\n{bootstrap}"], cwd=ROOT / "notebooks",
    check=False, capture_output=True, text=True, timeout=120,
  )
  assert result.returncode == 0, result.stdout + result.stderr
  assert result.stdout.count("course_root=") == 2

  control_prefix = code_cells[1].split("from course.backend", 1)[0]
  quick_prefix = control_prefix.replace('RUN_MODE = "FULL"', 'RUN_MODE = "QUICK"')
  mode_result = subprocess.run(
    [sys.executable, "-c", f"{bootstrap}\n{control_prefix}\nassert RUN_MODE == 'FULL'\n{quick_prefix}\nassert RUN_MODE == 'QUICK'"],
    cwd=ROOT, check=False, capture_output=True, text=True, timeout=120,
  )
  assert mode_result.returncode == 0, mode_result.stdout + mode_result.stderr


def test_bootstrap_rejects_a_stale_checkout():
  notebook = nbformat.read(STUDENT, as_version=4)
  bootstrap = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
  with tempfile.TemporaryDirectory() as directory:
    stale = Path(directory)
    (stale / "course").mkdir()
    (stale / "scripts").mkdir()
    (stale / "scripts/build_notebooks.py").touch()
    (stale / ".course-version").write_text("older-course\n")
    result = subprocess.run(
      [sys.executable, "-c", bootstrap], cwd=stale, check=False, capture_output=True, text=True, timeout=120,
    )
  assert result.returncode != 0
  assert "notebook expects course" in result.stderr


def test_notebook_links_work_outside_the_repository():
  for path in (STUDENT, SOLUTION):
    notebook = nbformat.read(path, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)
    assert "https://sssemil.github.io/learning-tinygrad/lessons/0001-training-foundations.html" in sources
    assert "../lessons/" not in sources
