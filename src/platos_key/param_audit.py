"""Exact parameter auditing and sequential temporary disk-cache management."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from platos_key.config import MAX_TEMP_DISK_BYTES, MAX_TOTAL_PARAMS


@dataclass(frozen=True)
class ParameterAudit:
    """Detailed breakdown of all parameters in the assembled <=130M package."""

    backbone_params: int
    embedding_params: int
    transformer_params: int
    alignment_map_params: int
    key_bank_params: int
    total_params: int
    max_allowed_params: int = MAX_TOTAL_PARAMS

    @property
    def within_budget(self) -> bool:
        return self.total_params <= self.max_allowed_params

    def to_dict(self) -> dict[str, int | bool]:
        data = asdict(self)
        data["within_budget"] = self.within_budget
        return data


def count_unique_module_parameters(module: nn.Module) -> int:
    """Count unique parameters in a module, avoiding double-counting tied weights."""
    seen_data_ptrs: set[int] = set()
    total = 0
    for param in module.parameters():
        ptr = param.data_ptr()
        if ptr not in seen_data_ptrs:
            seen_data_ptrs.add(ptr)
            total += param.numel()
    return total


def count_embedding_parameters(model: nn.Module) -> int:
    """Count unique embedding + lm_head parameters (tied weights counted once)."""
    seen_data_ptrs: set[int] = set()
    total = 0
    for name, param in model.named_parameters():
        if "embed_tokens" in name or "wte" in name or "lm_head" in name:
            ptr = param.data_ptr()
            if ptr not in seen_data_ptrs:
                seen_data_ptrs.add(ptr)
                total += param.numel()
    return total


def audit_package_parameters(
    backbone: nn.Module,
    alignment_tensors: dict[str, torch.Tensor] | None = None,
    key_bank_tensor: torch.Tensor | None = None,
    max_allowed_params: int = MAX_TOTAL_PARAMS,
) -> ParameterAudit:
    """Audit total parameter count across backbone, alignment maps, and key-bank."""
    backbone_params = count_unique_module_parameters(backbone)
    embedding_params = count_embedding_parameters(backbone)
    transformer_params = max(0, backbone_params - embedding_params)

    alignment_map_params = 0
    if alignment_tensors:
        for tensor in alignment_tensors.values():
            alignment_map_params += int(tensor.numel())

    key_bank_params = int(key_bank_tensor.numel()) if key_bank_tensor is not None else 0
    total_params = backbone_params + alignment_map_params + key_bank_params

    return ParameterAudit(
        backbone_params=backbone_params,
        embedding_params=embedding_params,
        transformer_params=transformer_params,
        alignment_map_params=alignment_map_params,
        key_bank_params=key_bank_params,
        total_params=total_params,
        max_allowed_params=max_allowed_params,
    )


def assert_within_param_budget(audit: ParameterAudit) -> None:
    """Raise ValueError if total parameters exceed the hard 130M cap."""
    if not audit.within_budget:
        raise ValueError(
            f"Parameter budget exceeded: total={audit.total_params:,} > "
            f"max={audit.max_allowed_params:,} "
            f"(backbone={audit.backbone_params:,}, maps={audit.alignment_map_params:,}, "
            f"key_bank={audit.key_bank_params:,})"
        )


def directory_size_bytes(path: Path) -> int:
    """Return total size in bytes of all regular files under `path`."""
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


class TemporaryDonorCache:
    """Sequential single-donor cache manager enforcing peak temporary disk discipline."""

    def __init__(self, cache_root: Path, max_bytes: int = MAX_TEMP_DISK_BYTES) -> None:
        self.cache_root = Path(cache_root)
        self.max_bytes = max_bytes
        self.peak_bytes: int = 0
        self.donor_peaks: dict[str, int] = {}

    @contextmanager
    def acquire(self, donor_name: str) -> Iterator[Path]:
        """Provide an isolated cache directory for one donor and purge it on exit."""
        donor_dir = self.cache_root / donor_name
        if donor_dir.exists():
            shutil.rmtree(donor_dir, ignore_errors=True)
        donor_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield donor_dir
        finally:
            current_bytes = directory_size_bytes(self.cache_root)
            donor_bytes = directory_size_bytes(donor_dir)
            self.donor_peaks[donor_name] = max(self.donor_peaks.get(donor_name, 0), donor_bytes)
            self.peak_bytes = max(self.peak_bytes, current_bytes)
            shutil.rmtree(donor_dir, ignore_errors=True)
            if self.cache_root.exists() and not any(self.cache_root.iterdir()):
                self.cache_root.rmdir()

    def check_budget(self) -> None:
        """Measure current cache root size and fail if it exceeds max_bytes."""
        current = directory_size_bytes(self.cache_root)
        self.peak_bytes = max(self.peak_bytes, current)
        if current > self.max_bytes:
            raise RuntimeError(
                f"Temporary donor cache exceeded budget: "
                f"{current / (1024**3):.2f} GiB > {self.max_bytes / (1024**3):.2f} GiB"
            )

    def assert_clean(self) -> None:
        """Verify zero donor cache files remain on disk."""
        remaining = directory_size_bytes(self.cache_root)
        if remaining > 0:
            raise RuntimeError(
                f"Donor cache not clean after build: {remaining:,} bytes remain in {self.cache_root}"
            )
