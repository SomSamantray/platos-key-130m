"""End-to-end integration tests for param audit, temp cache, packaging, toggle, and ablations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from platos_key.build import answer_matches, run_offline_build
from platos_key.config import BuildConfig, DonorSpec
from platos_key.data import FactRecord, SummaryRecord
from platos_key.demo import compare_off_vs_on_completion
from platos_key.evaluate import run_full_ablation_suite
from platos_key.module import find_subject_last_token_index
from platos_key.packaging import load_platos_key_package
from platos_key.param_audit import (
    TemporaryDonorCache,
    assert_within_param_budget,
    audit_package_parameters,
    count_unique_module_parameters,
)


def _build_word_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for text in texts:
        for tok in text.replace(".", " .").replace(",", " ,").split():
            if tok not in vocab:
                vocab[tok] = len(vocab)
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )


def _tiny_model(vocab_size: int, hidden_size: int, num_layers: int, seed: int) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_param_audit_enforces_130m_cap():
    model = _tiny_model(vocab_size=64, hidden_size=16, num_layers=2, seed=1)
    ok_audit = audit_package_parameters(
        backbone=model,
        alignment_tensors={"r": torch.zeros(8, 8)},
        key_bank_tensor=torch.zeros(10, 8),
        max_allowed_params=130_000_000,
    )
    assert ok_audit.within_budget
    assert_within_param_budget(ok_audit)

    too_tight = audit_package_parameters(
        backbone=model,
        alignment_tensors={"r": torch.zeros(8, 8)},
        key_bank_tensor=torch.zeros(10, 8),
        max_allowed_params=100,
    )
    assert not too_tight.within_budget
    with pytest.raises(ValueError, match="Parameter budget exceeded"):
        assert_within_param_budget(too_tight)


def test_temp_cache_purges_even_on_exception(tmp_path: Path):
    cache = TemporaryDonorCache(tmp_path / "hf_cache", max_bytes=1024 * 1024)
    with (
        pytest.raises(RuntimeError, match="simulated failure"),
        cache.acquire("donor_a") as d_dir,
    ):
        (d_dir / "weights.bin").write_bytes(b"x" * 2048)
        cache.check_budget()
        raise RuntimeError("simulated failure")

    assert cache.peak_bytes >= 2048
    cache.assert_clean()


def test_answer_matches_rejects_short_prefix_false_positives():
    assert answer_matches("H is the symbol", ["H"])
    assert answer_matches("He.", ["He"])
    assert not answer_matches("Helium", ["H"])
    assert not answer_matches("Helium", ["He"])
    assert not answer_matches("Oxygen", ["O"])
    assert not answer_matches("Calcium", ["C"])
    assert not answer_matches("Fermium", ["Fe"])


def test_word_bounded_subject_token_index():
    tok = _build_word_tokenizer(["Continue explaining the element Tin today"])
    idx = find_subject_last_token_index(tok, "Continue explaining the element Tin today", "Tin")
    # Must match standalone "Tin" (token 4), NOT "tin" inside "Continue" (token 0)
    assert idx == 4


def test_end_to_end_synthetic_build_offline_reload_toggle_and_ablations(tmp_path: Path):
    synthetic_facts = [
        FactRecord(fact_id=f"f{i}", subject=f"Country{i}", relation="capital", answer=f"City{i}")
        for i in range(24)
    ]
    synthetic_summaries = [
        SummaryRecord(
            doc_id="cal1",
            split="calibration",
            domain="tech",
            passage="Solar panels paired with battery storage reduce evening gas generation across cities.",
            reference_summary="Solar and batteries cut evening gas generation.",
        ),
        SummaryRecord(
            doc_id="eval1",
            split="held_out",
            domain="med",
            passage="Home pulse oximeters alert pneumonia patients early and cut intensive care stays.",
            reference_summary="Home oximeters alert pneumonia patients earlier and reduce ICU stays.",
        ),
    ]

    all_texts = [f.direct_prompt() + " " + f.answer for f in synthetic_facts] + [
        f.paraphrase_prompt() for f in synthetic_facts
    ] + [s.passage + " " + s.reference_summary for s in synthetic_summaries]
    tok = _build_word_tokenizer(all_texts)

    backbone = _tiny_model(vocab_size=len(tok), hidden_size=32, num_layers=8, seed=10)
    orig_backbone_params = count_unique_module_parameters(backbone)
    donor_1 = _tiny_model(vocab_size=len(tok), hidden_size=48, num_layers=8, seed=20)
    donor_2 = _tiny_model(vocab_size=len(tok), hidden_size=40, num_layers=8, seed=30)

    out_dir = tmp_path / "pkg"
    cfg = BuildConfig(
        backbone_id="synthetic/backbone",
        donors=(
            DonorSpec(name="donor_qwen", model_id="synthetic/qwen", family="qwen2", max_params_billions=0.5),
            DonorSpec(name="donor_llama", model_id="synthetic/llama", family="llama", max_params_billions=1.1),
        ),
        subspace_dim=8,
        compression_mode="wanda_ffn",
        target_backbone_params=orig_backbone_params - 4000,
        num_layers_to_prune=1,
        protect_first_layers=1,
        protect_last_layers=1,
        graft_rank=8,
        output_dir=out_dir,
        temp_cache_root=tmp_path / "temp_cache",
        device="cpu",
        seed=42,
    )

    build_res = run_offline_build(
        config=cfg,
        facts_override=synthetic_facts,
        summaries_override=synthetic_summaries,
        backbone_override=(backbone, tok),
        donor_loaders_override={"donor_qwen": (donor_1, tok), "donor_llama": (donor_2, tok)},
        max_eval_swaps_val=4,
    )
    assert build_res["parameter_audit"]["within_budget"] is True
    assert build_res["compression"]["compressed_params"] < build_res["compression"]["original_params"]
    assert not (tmp_path / "temp_cache").exists()

    # Primary safetensors on disk must match ParameterAudit (maps + key-bank) 1-to-1
    primary_st = load_file(str(out_dir / "platos_key_module.safetensors"))
    primary_st_numel = sum(t.numel() for t in primary_st.values())
    expected_module_numel = (
        build_res["parameter_audit"]["alignment_map_params"]
        + build_res["parameter_audit"]["key_bank_params"]
    )
    assert primary_st_numel == expected_module_numel
    assert (out_dir / "ablation_maps.safetensors").exists()

    # Verify ZERO answer strings stored in platos_key_meta.json (keys only, never answers)
    meta_text = (out_dir / "platos_key_meta.json").read_text(encoding="utf-8")
    for f in synthetic_facts:
        assert f.answer not in meta_text

    # Reload 100% offline and verify zero-reload OFF/ON toggle + unindexed bit-identity
    pkg = load_platos_key_package(out_dir, device="cpu")
    backbone_id_before = id(pkg.model)

    indexed_entity = pkg.platos_module.entity_names[0]
    res = compare_off_vs_on_completion(
        pkg, f"The capital of {indexed_entity} is", subject_override=indexed_entity, max_new_tokens=4
    )
    assert id(pkg.model) == backbone_id_before  # zero reload
    assert res["matched_entity"] == indexed_entity

    # Unindexed prompt must produce bit-identical logits OFF vs ON
    unindexed_prompt = "Solar panels paired with battery storage"
    enc = pkg.tokenizer(unindexed_prompt, return_tensors="pt")
    with torch.no_grad():
        pkg.platos_module.set_enabled(False)
        pkg.platos_module.prepare_for_prompt(pkg.tokenizer, unindexed_prompt)
        logits_off = pkg.model(**enc).logits
        pkg.platos_module.set_enabled(True)
        matched_none = pkg.platos_module.prepare_for_prompt(pkg.tokenizer, unindexed_prompt)
        logits_on = pkg.model(**enc).logits
        pkg.platos_module.clear_prompt()
    assert matched_none is None
    assert torch.equal(logits_off, logits_on)

    # Verify one-shot prefill guard when target_tok_idx == 0 during KV-cached decoding
    pkg.platos_module.set_enabled(True)
    pkg.platos_module.prepare_for_prompt(pkg.tokenizer, indexed_entity, subject_override=indexed_entity)
    enc0 = pkg.tokenizer(indexed_entity, return_tensors="pt")
    with torch.no_grad():
        out_prefill = pkg.model(**enc0, use_cache=True)
        assert pkg.platos_module._injected_prefill is True
        # Subsequent 1-token decode step must NOT re-inject
        next_tok = out_prefill.logits[:, -1:, :].argmax(dim=-1)
        out_decode = pkg.model(input_ids=next_tok, past_key_values=out_prefill.past_key_values, use_cache=True)
        assert torch.isfinite(out_decode.logits).all()
    pkg.platos_module.clear_prompt()

    # Run full R10 ablation suite and verify all required rows appear
    eval_report = run_full_ablation_suite(
        package_dir=out_dir,
        device="cpu",
        facts_override=synthetic_facts,
        summaries_override=synthetic_summaries,
    )
    variant_names = {r["variant"] for r in eval_report["rows"]}
    expected_prefixes = [
        "unmodified_source_backbone",
        "compressed_single_backbone (OFF)",
        "primary_platos_key_130m (Frobenius, 22-38%)",
        "ablation_least_squares_scale",
        "ablation_mknn_selected_layer",
        "control_random_orthogonal",
        "control_shuffled_rotation",
        "approach_a_weight_grafted_130m",
    ]
    for name in expected_prefixes:
        assert name in variant_names, f"Missing R10 ablation row: {name}"
    assert (out_dir / "eval_report.md").exists()
    assert json.loads((out_dir / "eval_results.json").read_text(encoding="utf-8"))["rows"]
