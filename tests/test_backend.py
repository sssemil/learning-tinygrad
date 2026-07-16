from __future__ import annotations

import os
import subprocess
import sys

import pytest

from course.backend import EXPECTED_TINYGRAD_COMMIT, configure_backend, resolve_dev, verify_tinygrad_revision


@pytest.mark.parametrize(("choice", "expected"), [
  ("CPU", "CPU"), ("NVIDIA", "NV"), ("CUDA", "CUDA"), ("AMD", "AMD"),
  ("METAL", "METAL"), ("OPENCL", "CL"), ("WEBGPU", "WEBGPU"), ("QCOM", "QCOM"),
])
def test_backend_aliases(choice: str, expected: str):
  assert resolve_dev(choice, environ={}) == expected


def test_auto_respects_external_dev(): assert resolve_dev("AUTO", environ={"DEV": "CPU:LLVM"}) == "CPU:LLVM"


def test_custom_dev(): assert resolve_dev("CUSTOM", "NV:CUDA:sm_89", {}) == "NV:CUDA:sm_89"


def test_custom_requires_target():
  with pytest.raises(ValueError): resolve_dev("CUSTOM", "", {})


def test_configure_sets_environment():
  env: dict[str, str] = {}
  assert configure_backend("NVIDIA", environ=env) == "NV"
  assert env["DEV"] == "NV"


def test_pinned_tinygrad_revision():
  assert verify_tinygrad_revision("tinygrad") == EXPECTED_TINYGRAD_COMMIT


@pytest.mark.parametrize("device", os.getenv("COURSE_TEST_DEVICES", "CPU").split(","))
def test_backend_smoke_subprocess(device: str):
  result = subprocess.run(
    [sys.executable, "scripts/check_backend.py", "--device", device],
    check=False, capture_output=True, text=True, timeout=120,
  )
  assert result.returncode == 0, result.stdout + result.stderr
  assert '"transpose_shape": [' in result.stdout
