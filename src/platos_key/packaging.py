"""Self-contained <=130M model package save/load with strict offline & parameter-cap checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from platos_key.config import MAX_TOTAL_PARAMS
from platos_key.math_core import PCABasis, ProcrustesMap
from platos_key.module import DonorAlignmentEntry, PlatosKeyModule
from platos_key.param_audit import (
    ParameterAudit,
    assert_within_param_budget,
    audit_package_parameters,
)


@dataclass
class LoadedPlatosKeyPackage:
    """Fully loaded, self-contained <=130M model + tokenizer + attached Plato's Key module."""

    model: AutoModelForCausalLM
    tokenizer: Any
    platos_module: PlatosKeyModule
    audit: ParameterAudit
    manifest: dict[str, Any]
    device: torch.device


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve torch device: CUDA (Colab L4/T4) -> Apple MPS (M2) -> CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _serialize_procrustes(prefix: str, pmap: ProcrustesMap, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    tensors[f"{prefix}.mean_a"] = pmap.mean_a.to(dtype=torch.float32, device="cpu").contiguous()
    tensors[f"{prefix}.mean_b"] = pmap.mean_b.to(dtype=torch.float32, device="cpu").contiguous()
    tensors[f"{prefix}.rotation"] = pmap.rotation.to(dtype=torch.float32, device="cpu").contiguous()
    return {"scale": float(pmap.scale), "scale_mode": pmap.scale_mode}


def _deserialize_procrustes(prefix: str, meta: dict[str, Any], tensors: dict[str, torch.Tensor]) -> ProcrustesMap:
    return ProcrustesMap(
        mean_a=tensors[f"{prefix}.mean_a"],
        mean_b=tensors[f"{prefix}.mean_b"],
        rotation=tensors[f"{prefix}.rotation"],
        scale=float(meta["scale"]),
        scale_mode=meta["scale_mode"],
    )


def save_platos_key_package(
    output_dir: Path,
    backbone_model,
    tokenizer,
    platos_module: PlatosKeyModule,
    manifest_extra: dict[str, Any] | None = None,
    max_allowed_params: int = MAX_TOTAL_PARAMS,
) -> ParameterAudit:
    """Save backbone, tokenizer, and embedded 256D Plato's Key module into one self-contained dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    audit = audit_package_parameters(
        backbone=backbone_model,
        alignment_tensors=platos_module.alignment_tensors(),
        key_bank_tensor=platos_module.key_bank_tensor_total(),
        max_allowed_params=max_allowed_params,
    )
    assert_within_param_budget(audit)

    backbone_dir = out / "backbone"
    backbone_dir.mkdir(parents=True, exist_ok=True)
    backbone_model.save_pretrained(backbone_dir, safe_serialization=True)
    tokenizer.save_pretrained(backbone_dir)

    # Primary package tensors match audit_package_parameters() 1-to-1 (strictly <=130M on disk)
    primary_tensors: dict[str, torch.Tensor] = {
        "recipient_pca.mean": platos_module.recipient_pca.mean.to(torch.float32).cpu().contiguous(),
        "recipient_pca.components": platos_module.recipient_pca.components.to(torch.float32).cpu().contiguous(),
    }
    ablation_tensors: dict[str, torch.Tensor] = {}

    donors_meta: list[dict[str, Any]] = []
    for d in platos_module.donors:
        p = f"donor.{d.donor_name}"
        d_meta: dict[str, Any] = {
            "donor_name": d.donor_name,
            "family": d.family,
            "donor_layer_idx": d.donor_layer_idx,
            "recipient_layer_idx": d.recipient_layer_idx,
            "mknn_donor_layer_idx": d.mknn_donor_layer_idx,
            "mknn_recipient_layer_idx": d.mknn_recipient_layer_idx,
            "validation_transfer_acc": float(d.validation_transfer_acc),
            "mknn_peak_score": float(d.mknn_peak_score),
            "procrustes_frobenius": _serialize_procrustes(
                f"{p}.frob", d.procrustes_frobenius, primary_tensors
            ),
            "procrustes_least_squares": _serialize_procrustes(
                f"{p}.ls", d.procrustes_least_squares, ablation_tensors
            ),
            "procrustes_random": _serialize_procrustes(
                f"{p}.rand", d.procrustes_random, ablation_tensors
            ),
            "procrustes_shuffled": _serialize_procrustes(
                f"{p}.shuf", d.procrustes_shuffled, ablation_tensors
            ),
            "has_mknn_map": d.procrustes_mknn is not None,
        }
        if d.procrustes_mknn is not None:
            d_meta["procrustes_mknn"] = _serialize_procrustes(
                f"{p}.mknn", d.procrustes_mknn, ablation_tensors
            )
        if d.recipient_pca_mknn is not None:
            if "recipient_pca_mknn.mean" not in ablation_tensors:
                ablation_tensors["recipient_pca_mknn.mean"] = (
                    d.recipient_pca_mknn.mean.to(torch.float32).cpu().clone().contiguous()
                )
                ablation_tensors["recipient_pca_mknn.components"] = (
                    d.recipient_pca_mknn.components.to(torch.float32).cpu().clone().contiguous()
                )
            d_meta["has_recipient_pca_mknn"] = True
        else:
            d_meta["has_recipient_pca_mknn"] = False
        donors_meta.append(d_meta)

    for donor_name, bank_tensor in platos_module.donor_key_bank.items():
        primary_tensors[f"key_bank.{donor_name}"] = bank_tensor.to(
            dtype=torch.float16, device="cpu"
        ).contiguous()
    for donor_name, bank_tensor in platos_module.donor_key_bank_mknn.items():
        ablation_tensors[f"key_bank_mknn.{donor_name}"] = bank_tensor.to(
            dtype=torch.float16, device="cpu"
        ).contiguous()

    save_file(primary_tensors, str(out / "platos_key_module.safetensors"))
    if ablation_tensors:
        save_file(ablation_tensors, str(out / "ablation_maps.safetensors"))

    module_meta = {
        "target_layer_idx": platos_module.target_layer_idx,
        "injection_alpha": platos_module.injection_alpha,
        "preserve_orthogonal": platos_module.preserve_orthogonal,
        "entity_names": platos_module.entity_names,
        "donors": donors_meta,
    }
    (out / "platos_key_meta.json").write_text(
        json.dumps(module_meta, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "parameter_audit": audit.to_dict(),
        "num_indexed_entities": len(platos_module.entity_names),
        "donors": [
            {
                "name": d.donor_name,
                "family": d.family,
                "donor_layer_idx": d.donor_layer_idx,
                "recipient_layer_idx": d.recipient_layer_idx,
                "mknn_donor_layer_idx": d.mknn_donor_layer_idx,
                "mknn_recipient_layer_idx": d.mknn_recipient_layer_idx,
                "validation_transfer_acc": d.validation_transfer_acc,
                "mknn_peak_score": d.mknn_peak_score,
            }
            for d in platos_module.donors
        ],
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    (out / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def load_platos_key_package(
    package_dir: Path,
    device: str = "auto",
    dtype: torch.dtype | None = None,
    max_allowed_params: int = MAX_TOTAL_PARAMS,
) -> LoadedPlatosKeyPackage:
    """Load the self-contained <=130M model completely offline (`local_files_only=True`)."""
    pkg = Path(package_dir)
    backbone_dir = pkg / "backbone"
    dev = resolve_device(device)
    if dtype is None:
        dtype = torch.float16 if dev.type in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(backbone_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        backbone_dir,
        local_files_only=True,
        dtype=dtype,
    ).to(dev)
    model.eval()

    tensors = load_file(str(pkg / "platos_key_module.safetensors"))
    ablation_path = pkg / "ablation_maps.safetensors"
    if ablation_path.exists():
        tensors.update(load_file(str(ablation_path)))
    module_meta = json.loads((pkg / "platos_key_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((pkg / "build_manifest.json").read_text(encoding="utf-8"))

    recipient_pca = PCABasis(
        mean=tensors["recipient_pca.mean"],
        components=tensors["recipient_pca.components"],
    )

    donors: list[DonorAlignmentEntry] = []
    donor_key_bank: dict[str, torch.Tensor] = {}
    donor_key_bank_mknn: dict[str, torch.Tensor] = {}

    for d_meta in module_meta["donors"]:
        name = d_meta["donor_name"]
        p = f"donor.{name}"
        pmap_mknn = (
            _deserialize_procrustes(f"{p}.mknn", d_meta["procrustes_mknn"], tensors)
            if d_meta.get("has_mknn_map")
            else None
        )
        pca_mknn = (
            PCABasis(
                mean=tensors["recipient_pca_mknn.mean"],
                components=tensors["recipient_pca_mknn.components"],
            )
            if (d_meta.get("has_recipient_pca_mknn") and "recipient_pca_mknn.mean" in tensors)
            else None
        )
        donors.append(
            DonorAlignmentEntry(
                donor_name=name,
                family=d_meta["family"],
                donor_layer_idx=int(d_meta["donor_layer_idx"]),
                recipient_layer_idx=int(d_meta["recipient_layer_idx"]),
                mknn_donor_layer_idx=int(d_meta["mknn_donor_layer_idx"]),
                mknn_recipient_layer_idx=int(d_meta["mknn_recipient_layer_idx"]),
                validation_transfer_acc=float(d_meta["validation_transfer_acc"]),
                mknn_peak_score=float(d_meta["mknn_peak_score"]),
                procrustes_frobenius=_deserialize_procrustes(f"{p}.frob", d_meta["procrustes_frobenius"], tensors),
                procrustes_least_squares=_deserialize_procrustes(f"{p}.ls", d_meta["procrustes_least_squares"], tensors),
                procrustes_random=_deserialize_procrustes(f"{p}.rand", d_meta["procrustes_random"], tensors),
                procrustes_shuffled=_deserialize_procrustes(f"{p}.shuf", d_meta["procrustes_shuffled"], tensors),
                procrustes_mknn=pmap_mknn,
                recipient_pca_mknn=pca_mknn,
            )
        )
        if f"key_bank.{name}" in tensors:
            donor_key_bank[name] = tensors[f"key_bank.{name}"]
        if f"key_bank_mknn.{name}" in tensors:
            donor_key_bank_mknn[name] = tensors[f"key_bank_mknn.{name}"]

    platos_module = PlatosKeyModule(
        recipient_pca=recipient_pca,
        target_layer_idx=int(module_meta["target_layer_idx"]),
        donors=donors,
        entity_names=list(module_meta["entity_names"]),
        donor_key_bank=donor_key_bank,
        donor_key_bank_mknn=donor_key_bank_mknn,
        injection_alpha=float(module_meta.get("injection_alpha", 1.0)),
        preserve_orthogonal=bool(module_meta.get("preserve_orthogonal", False)),
    )
    platos_module.attach(model)

    audit = audit_package_parameters(
        backbone=model,
        alignment_tensors=platos_module.alignment_tensors(),
        key_bank_tensor=platos_module.key_bank_tensor_total(),
        max_allowed_params=max_allowed_params,
    )
    assert_within_param_budget(audit)

    return LoadedPlatosKeyPackage(
        model=model,
        tokenizer=tokenizer,
        platos_module=platos_module,
        audit=audit,
        manifest=manifest,
        device=dev,
    )
