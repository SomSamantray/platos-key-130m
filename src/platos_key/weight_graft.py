"""Approach A comparison: closed-form Procrustes-aligned MLP subspace weight grafting."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from platos_key.compression import get_transformer_layers
from platos_key.math_core import ProcrustesMap


@dataclass(frozen=True)
class WeightGraftReport:
    """Telemetry from closed-form Approach A weight grafting."""

    recipient_layer_idx: int
    donor_layer_idx: int
    graft_rank: int
    graft_alpha: float
    delta_frobenius_norm: float
    target_frobenius_norm: float


def _get_mlp_down_proj(layer: nn.Module) -> nn.Linear:
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    raise AttributeError(f"Unsupported MLP structure for weight grafting: {type(layer).__name__}")


@torch.no_grad()
def extract_donor_mlp_subspace(
    donor_layer: nn.Module,
    rank: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract top-r left singular vectors and singular values of donor MLP down_proj.

    Returns compact CPU float32 tensors (u_d: [d_donor, r], s_d: [r]) so the donor
    checkpoint can be deleted immediately after extraction.
    """
    down_proj = _get_mlp_down_proj(donor_layer)
    w = down_proj.weight.detach().to(dtype=torch.float32, device="cpu")  # [d_donor, d_ff]
    u, s, _ = torch.linalg.svd(w, full_matrices=False)
    r = min(rank, int(s.shape[0]))
    return u[:, :r].contiguous(), s[:r].contiguous()


@torch.no_grad()
def apply_procrustes_weight_graft(
    recipient_model: nn.Module,
    recipient_layer_idx: int,
    donor_layer_idx: int,
    donor_u: torch.Tensor,  # [d_donor, r]
    donor_s: torch.Tensor,  # [r]
    full_procrustes: ProcrustesMap,  # maps d_donor -> d_recipient
    graft_alpha: float = 0.08,
) -> WeightGraftReport:
    """Blend a Procrustes-rotated donor MLP output subspace into the recipient down_proj.

    Projects the recipient's down_proj columns onto the Procrustes-aligned donor
    output basis `B_aligned = qr(R @ U_donor)` and applies a norm-calibrated closed-form
    residual update with zero added parameters and zero backpropagation.
    """
    layers = get_transformer_layers(recipient_model)
    down_proj = _get_mlp_down_proj(layers[recipient_layer_idx])
    orig_dtype = down_proj.weight.dtype
    orig_device = down_proj.weight.device

    w_rec = down_proj.weight.detach().to(dtype=torch.float32, device="cpu")  # [d_rec, d_ff]
    rot = full_procrustes.rotation.to(dtype=torch.float32, device="cpu")  # [d_rec, d_donor]
    u_d = donor_u.to(dtype=torch.float32, device="cpu")
    s_d = donor_s.to(dtype=torch.float32, device="cpu")

    # Rotate donor's top output directions into recipient residual coordinates
    aligned_raw = rot @ u_d  # [d_rec, r]
    q_aligned, _ = torch.linalg.qr(aligned_raw)  # [d_rec, eff_r] orthonormal columns
    eff_r = int(q_aligned.shape[1])

    # Weight each aligned direction by normalized donor spectral energy
    s_eff = s_d[:eff_r]
    spec_weights = s_eff / s_eff.mean().clamp_min(1e-8)
    weighted_proj = (q_aligned * spec_weights.unsqueeze(0)) @ (q_aligned.T @ w_rec)

    # Calibrate delta Frobenius norm relative to the recipient weight matrix
    delta = weighted_proj - w_rec
    w_norm = float(torch.linalg.norm(w_rec, ord="fro").item())
    d_norm = float(torch.linalg.norm(delta, ord="fro").item())
    if d_norm > 1e-8:
        scaled_delta = delta * (graft_alpha * w_norm / d_norm)
    else:
        scaled_delta = torch.zeros_like(delta)

    updated = (w_rec + scaled_delta).to(device=orig_device, dtype=orig_dtype)
    down_proj.weight.copy_(updated)

    return WeightGraftReport(
        recipient_layer_idx=recipient_layer_idx,
        donor_layer_idx=donor_layer_idx,
        graft_rank=int(u_d.shape[1]),
        graft_alpha=graft_alpha,
        delta_frobenius_norm=float(torch.linalg.norm(scaled_delta, ord="fro").item()),
        target_frobenius_norm=w_norm,
    )
