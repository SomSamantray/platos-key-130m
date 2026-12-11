"""Closed-form Wanda FFN channel pruning and ShortGPT Block-Influence layer trimming (zero backprop)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CompressionReport:
    """Record of closed-form compression decisions (Wanda FFN trim or layer pruning)."""

    method: str
    original_num_layers: int
    pruned_layer_indices: tuple[int, ...]
    final_num_layers: int
    original_intermediate_size: int
    final_intermediate_size: int
    block_influence_scores: tuple[float, ...]
    original_params: int
    compressed_params: int


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList on standard HF causal LM architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(f"Unsupported model structure for layer access: {type(model).__name__}")


def _set_transformer_layers(model: nn.Module, new_layers: nn.ModuleList) -> None:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        model.model.layers = new_layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        model.transformer.h = new_layers
    else:
        raise AttributeError(f"Unsupported model structure: {type(model).__name__}")

    # Re-index self_attn.layer_idx so KV-cache indexing stays contiguous after pruning
    for new_idx, layer in enumerate(new_layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "layer_idx"):
            attn.layer_idx = new_idx

    if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = len(new_layers)


@torch.no_grad()
def compute_block_influence(
    model: nn.Module,
    tokenizer,
    calibration_texts: Sequence[str],
    device: torch.device,
    max_length: int = 128,
) -> list[float]:
    """Compute ShortGPT Block Influence BI_l = 1 - E[cos(h_in, h_out)] for each layer."""
    layers = get_transformer_layers(model)
    num_layers = len(layers)
    cos_sums = torch.zeros(num_layers, dtype=torch.float64)
    token_counts = torch.zeros(num_layers, dtype=torch.float64)

    model.eval()
    for text in calibration_texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states  # length num_layers + 1
        for idx in range(num_layers):
            h_in = hidden_states[idx][0].to(torch.float32)
            h_out = hidden_states[idx + 1][0].to(torch.float32)
            cos = torch.nn.functional.cosine_similarity(h_in, h_out, dim=-1)
            cos_sums[idx] += float(cos.sum().item())
            token_counts[idx] += float(cos.numel())

    scores: list[float] = []
    for idx in range(num_layers):
        denom = max(float(token_counts[idx].item()), 1.0)
        mean_cos = float(cos_sums[idx].item()) / denom
        scores.append(max(0.0, 1.0 - mean_cos))
    return scores


def select_layers_to_prune(
    bi_scores: Sequence[float],
    num_layers_to_prune: int,
    protect_first: int = 5,
    protect_last: int = 5,
    causal_depth_range: tuple[float, float] = (0.22, 0.38),
) -> tuple[int, ...]:
    """Select the lowest Block-Influence layers outside protected early, causal, and late bands."""
    if num_layers_to_prune <= 0:
        return ()
    total = len(bi_scores)
    causal_lo = int(total * causal_depth_range[0])
    causal_hi = int(total * causal_depth_range[1]) + 1

    candidates: list[tuple[float, int]] = []
    for idx, score in enumerate(bi_scores):
        if idx < protect_first or idx >= total - protect_last:
            continue
        if causal_lo <= idx <= causal_hi:
            continue
        candidates.append((score, idx))

    if len(candidates) < num_layers_to_prune:
        # Fallback: relax causal band only if model is very shallow (e.g., synthetic tests)
        candidates = [
            (score, idx)
            for idx, score in enumerate(bi_scores)
            if 1 <= idx < total - 1
        ]

    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = sorted(idx for _, idx in candidates[:num_layers_to_prune])
    return tuple(chosen)


@torch.no_grad()
def prune_layers_closed_form(
    model: nn.Module,
    pruned_indices: Sequence[int],
    bi_scores: Sequence[float] | None = None,
) -> CompressionReport:
    """Remove selected redundant layers in place without gradient updates."""
    from platos_key.param_audit import count_unique_module_parameters

    layers = get_transformer_layers(model)
    orig_layers = len(layers)
    orig_params = count_unique_module_parameters(model)

    prune_set = set(pruned_indices)
    kept = nn.ModuleList([layer for idx, layer in enumerate(layers) if idx not in prune_set])
    _set_transformer_layers(model, kept)

    compressed_params = count_unique_module_parameters(model)
    ff_size = int(getattr(getattr(model, "config", None), "intermediate_size", 0))
    return CompressionReport(
        method="layer_prune",
        original_num_layers=orig_layers,
        pruned_layer_indices=tuple(sorted(prune_set)),
        final_num_layers=len(kept),
        original_intermediate_size=ff_size,
        final_intermediate_size=ff_size,
        block_influence_scores=tuple(bi_scores) if bi_scores is not None else (),
        original_params=orig_params,
        compressed_params=compressed_params,
    )


@torch.no_grad()
def prune_ffn_wanda_closed_form(
    model: nn.Module,
    tokenizer,
    calibration_texts: Sequence[str],
    target_backbone_params: int,
    device: torch.device,
    max_length: int = 128,
    align_multiple: int = 8,
) -> CompressionReport:
    """Closed-form uniform Wanda FFN channel trimming preserving 100% of Transformer layers.

    Scores every SwiGLU FFN neuron j by `||W_down[:, j]||_2 * sqrt(sum(act_j^2))` on
    calibration activations (zero backpropagation) and trims uniformly across all layers
    so `config.intermediate_size` stays standard and total backbone params fit `target_backbone_params`.
    """
    from platos_key.param_audit import count_unique_module_parameters

    layers = get_transformer_layers(model)
    num_layers = len(layers)
    orig_params = count_unique_module_parameters(model)
    orig_ff = int(model.config.intermediate_size)
    hidden_size = int(model.config.hidden_size)

    if orig_params <= target_backbone_params:
        return CompressionReport(
            method="wanda_ffn",
            original_num_layers=num_layers,
            pruned_layer_indices=(),
            final_num_layers=num_layers,
            original_intermediate_size=orig_ff,
            final_intermediate_size=orig_ff,
            block_influence_scores=(),
            original_params=orig_params,
            compressed_params=orig_params,
        )

    # Each removed FFN channel across all layers saves num_layers * 3 * hidden_size params
    params_per_channel_all_layers = num_layers * 3 * hidden_size
    excess = orig_params - target_backbone_params
    channels_to_drop = (excess + params_per_channel_all_layers - 1) // params_per_channel_all_layers
    eff_align = min(align_multiple, orig_ff)
    raw_new_ff = max(eff_align, orig_ff - channels_to_drop)
    new_ff = min(orig_ff, max(eff_align, (raw_new_ff // eff_align) * eff_align))

    act_sq = [torch.zeros(orig_ff, dtype=torch.float64) for _ in range(num_layers)]
    handles = []
    for l_idx in range(num_layers):
        def _make_hook(idx: int):
            def _h(_mod, inp, _out):
                x = inp[0].detach().to(torch.float32)
                act_sq[idx] += (x * x).sum(dim=(0, 1)).cpu().to(torch.float64)
            return _h
        handles.append(layers[l_idx].mlp.down_proj.register_forward_hook(_make_hook(l_idx)))

    model.eval()
    try:
        for text in calibration_texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            model(input_ids=enc["input_ids"].to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    for l_idx in range(num_layers):
        mlp = layers[l_idx].mlp
        w_down = mlp.down_proj.weight.detach().to(torch.float32).cpu()
        w_gate = mlp.gate_proj.weight.detach().to(torch.float32).cpu()
        w_up = mlp.up_proj.weight.detach().to(torch.float32).cpu()

        act_rms = torch.sqrt(act_sq[l_idx].to(torch.float32).clamp_min(1e-12))
        importance = torch.linalg.norm(w_down, dim=0) * act_rms
        keep = torch.topk(importance, k=new_ff, largest=True).indices.sort().values

        dev = mlp.down_proj.weight.device
        dt = mlp.down_proj.weight.dtype
        has_gate_bias = mlp.gate_proj.bias is not None
        has_up_bias = mlp.up_proj.bias is not None
        has_down_bias = mlp.down_proj.bias is not None

        new_gate = nn.Linear(w_gate.shape[1], new_ff, bias=has_gate_bias, device=dev, dtype=dt)
        new_up = nn.Linear(w_up.shape[1], new_ff, bias=has_up_bias, device=dev, dtype=dt)
        new_down = nn.Linear(new_ff, w_down.shape[0], bias=has_down_bias, device=dev, dtype=dt)
        new_gate.weight.copy_(w_gate[keep].to(device=dev, dtype=dt))
        new_up.weight.copy_(w_up[keep].to(device=dev, dtype=dt))
        new_down.weight.copy_(w_down[:, keep].to(device=dev, dtype=dt))
        if has_gate_bias:
            new_gate.bias.copy_(mlp.gate_proj.bias.detach()[keep.to(dev)])
        if has_up_bias:
            new_up.bias.copy_(mlp.up_proj.bias.detach()[keep.to(dev)])
        if has_down_bias:
            new_down.bias.copy_(mlp.down_proj.bias.detach())
        mlp.gate_proj = new_gate
        mlp.up_proj = new_up
        mlp.down_proj = new_down

    model.config.intermediate_size = new_ff
    compressed_params = count_unique_module_parameters(model)
    return CompressionReport(
        method="wanda_ffn",
        original_num_layers=num_layers,
        pruned_layer_indices=(),
        final_num_layers=num_layers,
        original_intermediate_size=orig_ff,
        final_intermediate_size=new_ff,
        block_influence_scores=(),
        original_params=orig_params,
        compressed_params=compressed_params,
    )
