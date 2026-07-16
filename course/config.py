from __future__ import annotations

import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RunConfig:
  mode: str
  seed: int
  batch_size: int
  ae_steps: int
  sweep_steps: int
  denoise_steps: int
  conv_steps: int
  head_steps: int
  eval_examples: int

  @classmethod
  def from_environment(cls) -> "RunConfig":
    requested = os.getenv("COURSE_RUN_MODE", "QUICK" if os.getenv("COURSE_FAST") == "1" else "FULL").upper()
    if requested == "QUICK":
      return cls("QUICK", 7, 32, 5, 2, 5, 5, 5, 128)
    if requested == "FULL":
      return cls("FULL", 7, 256, 600, 150, 300, 300, 400, 1000)
    raise ValueError("COURSE_RUN_MODE must be FULL or QUICK")

  def to_dict(self) -> dict[str, int | str]: return asdict(self)
