#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from course.backend import configure_backend, run_backend_preflight


def main() -> None:
  parser = argparse.ArgumentParser(description="Check a tinygrad backend in a clean process")
  parser.add_argument("--device", default="AUTO")
  parser.add_argument("--custom-dev", default="")
  args = parser.parse_args()
  requested = configure_backend(args.device, args.custom_dev)
  try:
    report = run_backend_preflight(requested)
  except Exception as exc:
    raise SystemExit(
      f"Backend {requested or 'AUTO'} failed: {exc}\n"
      "Try a supported target or fall back explicitly with --device CPU."
    ) from exc
  print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__": main()
