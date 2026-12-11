#!/usr/bin/env python3
"""CLI entrypoint for live interactive demo and scripted OFF/ON toggle showcase."""

from __future__ import annotations

import argparse
from pathlib import Path

from platos_key.demo import run_interactive_repl, run_showcase


def main() -> None:
    p = argparse.ArgumentParser(description="Run Plato's Key <=130M live demo.")
    p.add_argument("--package-dir", type=Path, default=Path("artifacts/platos-key-130m"))
    p.add_argument("--device", default="auto")
    p.add_argument("--showcase", action="store_true", help="Run scripted side-by-side showcase.")
    args = p.parse_args()

    if args.showcase:
        run_showcase(package_dir=args.package_dir, device=args.device)
    else:
        run_interactive_repl(package_dir=args.package_dir, device=args.device)


if __name__ == "__main__":
    main()
