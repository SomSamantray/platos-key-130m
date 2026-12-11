#!/usr/bin/env python3
"""CLI entrypoint for reproducible Plato's Key 130M ablation benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from platos_key.evaluate import run_full_ablation_suite


def main() -> None:
    p = argparse.ArgumentParser(description="Run reproducible R10 ablation suite.")
    p.add_argument("--package-dir", type=Path, default=Path("artifacts/platos-key-130m"))
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    run_full_ablation_suite(package_dir=args.package_dir, device=args.device)
    report_path = args.package_dir / "eval_report.md"
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
