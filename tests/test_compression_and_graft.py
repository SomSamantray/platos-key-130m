"""Unit tests for closed-form BI layer pruning and Approach A Procrustes weight grafting."""

from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from platos_key.compression import (
    get_transformer_layers,
    prune_ffn_wanda_closed_form,
    prune_layers_closed_form,
    select_layers_to_prune,
)
from platos_key.math_core import fit_procrustes
from platos_key.param_audit import count_unique_module_parameters
from platos_key.weight_graft import (
    apply_procrustes_weight_graft,
    extract_donor_mlp_subspace,
)


def _make_tiny_llama(num_layers: int = 10, hidden_size: int = 32, vocab_size: int = 128) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    torch.manual_seed(42)
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_select_layers_protects_early_causal_and_late_bands():
    # 30-layer SmolLM2 geometry: causal band 22-38% is layers 6..12
    bi = [0.5] * 30
    bi[0] = 0.01  # protected early
    bi[8] = 0.01  # protected causal
    bi[28] = 0.01  # protected late
    bi[18] = 0.02  # prunable
    bi[21] = 0.03  # prunable
    chosen = select_layers_to_prune(
        bi_scores=bi,
        num_layers_to_prune=2,
        protect_first=5,
        protect_last=5,
        causal_depth_range=(0.22, 0.38),
    )
    assert chosen == (18, 21)


def test_prune_layers_reduces_params_and_keeps_forward_valid():
    model = _make_tiny_llama(num_layers=10, hidden_size=32)
    before = count_unique_module_parameters(model)
    report = prune_layers_closed_form(model, pruned_indices=(6, 7))
    after = count_unique_module_parameters(model)

    assert report.original_num_layers == 10
    assert report.final_num_layers == 8
    assert after < before
    assert model.config.num_hidden_layers == 8

    # Verify contiguous layer_idx and working forward + KV cache
    for idx, layer in enumerate(get_transformer_layers(model)):
        assert layer.self_attn.layer_idx == idx
    inp = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        out = model(input_ids=inp, use_cache=True)
    assert torch.isfinite(out.logits).all()


def test_approach_a_procrustes_weight_graft_preserves_params_and_finiteness():
    recipient = _make_tiny_llama(num_layers=8, hidden_size=32)
    donor = _make_tiny_llama(num_layers=8, hidden_size=48)
    params_before = count_unique_module_parameters(recipient)

    donor_u, donor_s = extract_donor_mlp_subspace(get_transformer_layers(donor)[3], rank=16)
    z_a = torch.randn(40, 48)
    z_b = torch.randn(40, 32)
    pmap = fit_procrustes(z_a, z_b, scale_mode="frobenius")

    report = apply_procrustes_weight_graft(
        recipient_model=recipient,
        recipient_layer_idx=2,
        donor_layer_idx=3,
        donor_u=donor_u,
        donor_s=donor_s,
        full_procrustes=pmap,
        graft_alpha=0.08,
    )
    assert count_unique_module_parameters(recipient) == params_before
    assert report.delta_frobenius_norm > 0
    assert abs(report.delta_frobenius_norm / report.target_frobenius_norm - 0.08) < 1e-4

    inp = torch.randint(0, 128, (1, 5))
    with torch.no_grad():
        logits = recipient(input_ids=inp).logits
    assert torch.isfinite(logits).all()


def test_wanda_ffn_pruning_preserves_all_layers_and_hits_target():
    model = _make_tiny_llama(num_layers=6, hidden_size=32, vocab_size=64)
    orig_params = count_unique_module_parameters(model)
    target = orig_params - 4000

    class _DummyTok:
        def __call__(self, text, return_tensors="pt", truncation=True, max_length=128):
            return {"input_ids": torch.randint(0, 64, (1, 8))}

    report = prune_ffn_wanda_closed_form(
        model=model,
        tokenizer=_DummyTok(),
        calibration_texts=["alpha beta", "gamma delta"],
        target_backbone_params=target,
        device=torch.device("cpu"),
    )
    assert report.method == "wanda_ffn"
    assert report.final_num_layers == 6
    assert report.final_intermediate_size < report.original_intermediate_size
    assert report.compressed_params <= target
    inp = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        out = model(input_ids=inp, use_cache=True)
    assert torch.isfinite(out.logits).all()
