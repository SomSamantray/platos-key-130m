#!/usr/bin/env python3
"""CLI entrypoint for sequential zero-backprop Plato's Key <=130M assembly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from platos_key.build import run_offline_build
from platos_key.config import DEFAULT_DONORS, BuildConfig, DonorSpec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Plato's Key <=130M model (zero backpropagation).")
    p.add_argument("--backbone-id", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/platos-key-130m"))
    p.add_argument("--temp-cache-root", type=Path, default=Path(".hf_cache"))
    p.add_argument("--subspace-dim", type=int, default=256)
    p.add_argument(
        "--compression-mode",
        choices=("wanda_ffn", "layer_prune"),
        default="wanda_ffn",
        help="Closed-form compression method (default: wanda_ffn preserves all layers).",
    )
    p.add_argument("--target-backbone-params", type=int, default=128_800_000)
    p.add_argument("--prune-layers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--add-smol360-donor",
        action="store_true",
        help="Include SmolLM2-360M-Instruct as a third donor alongside Qwen2.5-0.5B and TinyLlama-1.1B.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    donors = list(DEFAULT_DONORS)
    if args.add_smol360_donor:
        donors.append(
            DonorSpec(
                name="smollm2_360m",
                model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
                family="smollm2",
                max_params_billions=0.36,
            )
        )
    cfg = BuildConfig(
        backbone_id=args.backbone_id,
        donors=tuple(donors),
        subspace_dim=args.subspace_dim,
        compression_mode=args.compression_mode,
        target_backbone_params=args.target_backbone_params,
        num_layers_to_prune=args.prune_layers,
        output_dir=args.output_dir,
        temp_cache_root=args.temp_cache_root,
        device=args.device,
        seed=args.seed,
    )
    summary = run_offline_build(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
