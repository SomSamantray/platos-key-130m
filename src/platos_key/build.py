"""Sequential zero-backprop offline assembly pipeline for Plato's Key <=130M."""

from __future__ import annotations

import copy
import gc
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from platos_key.compression import (
    CompressionReport,
    compute_block_influence,
    get_transformer_layers,
    prune_ffn_wanda_closed_form,
    prune_layers_closed_form,
    select_layers_to_prune,
)
from platos_key.config import BuildConfig
from platos_key.data import (
    FactRecord,
    FactSplits,
    SummaryRecord,
    assert_disjoint_splits,
    assert_disjoint_summaries,
    load_facts,
    load_summaries,
    split_facts_by_subject,
)
from platos_key.math_core import (
    PCABasis,
    ProcrustesMap,
    compute_mknn,
    fit_pca,
    fit_procrustes,
    fit_subspace_procrustes,
)
from platos_key.module import (
    DonorAlignmentEntry,
    PlatosKeyModule,
    find_subject_last_token_index,
)
from platos_key.packaging import resolve_device, save_platos_key_package
from platos_key.param_audit import (
    ParameterAudit,
    TemporaryDonorCache,
    assert_within_param_budget,
    audit_package_parameters,
)
from platos_key.weight_graft import (
    WeightGraftReport,
    apply_procrustes_weight_graft,
    extract_donor_mlp_subspace,
)


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(cleaned.split())


def answer_matches(prediction: str, accepted_answers: Sequence[str]) -> bool:
    """Check whether a greedy continuation contains an exact whole-token accepted answer."""
    pred_norm = _normalize_text(prediction)
    if not pred_norm:
        return False
    padded_pred = f" {pred_norm} "
    for ans in accepted_answers:
        ans_norm = _normalize_text(ans)
        if not ans_norm:
            continue
        if f" {ans_norm} " in padded_pred:
            return True
    return False


@torch.no_grad()
def greedy_complete(
    model: nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 8,
) -> str:
    """Generate a short deterministic greedy continuation for factual completion."""
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    gen_ids = out[0, input_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def extract_subject_activations(
    model: nn.Module,
    tokenizer,
    facts: Sequence[FactRecord],
    layer_indices: Sequence[int],
    device: torch.device,
) -> tuple[dict[int, torch.Tensor], list[int]]:
    """Extract hidden states at the last subject token across requested decoder layers.

    Note: `outputs.hidden_states[layer_idx + 1]` is the exact output tensor of
    `model.layers[layer_idx]`, matching `register_forward_hook` on `model.layers[layer_idx]`.
    Returns `(layer_idx -> [N_valid, d] float32 CPU tensor, valid_indices)`.
    """
    model.eval()
    collected: dict[int, list[torch.Tensor]] = {idx: [] for idx in layer_indices}
    valid_indices: list[int] = []

    for i, fact in enumerate(facts):
        prompt = fact.direct_prompt()
        tok_idx = find_subject_last_token_index(tokenizer, prompt, fact.subject)
        if tok_idx is None:
            continue
        enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        if tok_idx >= input_ids.shape[1]:
            continue

        outputs = model(
            input_ids=input_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = outputs.hidden_states
        for layer_idx in layer_indices:
            vec = hs[layer_idx + 1][0, tok_idx].detach().to(dtype=torch.float32, device="cpu")
            collected[layer_idx].append(vec)
        valid_indices.append(i)

    stacked = {
        layer_idx: torch.stack(vecs, dim=0) if vecs else torch.empty(0)
        for layer_idx, vecs in collected.items()
    }
    return stacked, valid_indices


@torch.no_grad()
def score_causal_swap_transfer(
    recipient_model: nn.Module,
    recipient_tokenizer,
    val_facts: Sequence[FactRecord],
    donor_val_acts: torch.Tensor,  # [N_val, d_donor]
    pca_a: PCABasis,
    pca_b: PCABasis,
    pmap: ProcrustesMap,
    recipient_layer_idx: int,
    device: torch.device,
    max_swaps: int = 32,
) -> float:
    """Measure validation causal swap transfer accuracy (Plato's Key Fig. 1 protocol).

    Swaps the rotated donor key of `val_facts[i]` into a different same-relation
    prompt `val_facts[j]` at `recipient_layer_idx`, and checks whether the recipient
    flips its prediction toward `val_facts[i].answer`.
    """
    if len(val_facts) < 2:
        return 0.0

    # Group validation facts by relation to form valid cross-subject swap pairs
    by_rel: dict[str, list[int]] = {}
    for idx, f in enumerate(val_facts):
        by_rel.setdefault(f.relation, []).append(idx)

    swap_pairs: list[tuple[int, int]] = []
    for indices in by_rel.values():
        if len(indices) < 2:
            continue
        for pos, src_idx in enumerate(indices):
            dst_idx = indices[(pos + 1) % len(indices)]
            if val_facts[src_idx].answer.lower() != val_facts[dst_idx].answer.lower():
                swap_pairs.append((src_idx, dst_idx))
    swap_pairs = swap_pairs[:max_swaps]
    if not swap_pairs:
        return 0.0

    layers = get_transformer_layers(recipient_model)
    target_layer = layers[recipient_layer_idx]
    active_state: list[tuple[int, torch.Tensor] | None] = [None]

    def _swap_hook(_mod, _inp, out):
        if active_state[0] is None:
            return out
        tok_idx, vec = active_state[0]
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.ndim != 3 or tok_idx >= hidden.shape[1]:
            return out
        patched = hidden.clone()
        patched[:, tok_idx, :] = vec.to(device=patched.device, dtype=patched.dtype).unsqueeze(0)
        return (patched, *out[1:]) if isinstance(out, tuple) else patched

    handle = target_layer.register_forward_hook(_swap_hook)
    hits = 0
    total = 0
    try:
        for src_idx, dst_idx in swap_pairs:
            dst_fact = val_facts[dst_idx]
            src_fact = val_facts[src_idx]
            dst_prompt = dst_fact.direct_prompt()
            tok_idx = find_subject_last_token_index(recipient_tokenizer, dst_prompt, dst_fact.subject)
            if tok_idx is None:
                continue

            c_a = pca_a.project(donor_val_acts[src_idx : src_idx + 1])
            mapped_256 = pmap.transform(c_a)
            aligned_vec = pca_b.reconstruct(mapped_256)[0]

            active_state[0] = (tok_idx, aligned_vec)
            pred = greedy_complete(
                recipient_model,
                recipient_tokenizer,
                dst_prompt,
                device=device,
                max_new_tokens=6,
            )
            active_state[0] = None

            total += 1
            if answer_matches(pred, src_fact.accepted_answers()):
                hits += 1
    finally:
        handle.remove()

    return hits / float(max(total, 1))


def _candidate_layer_indices(
    num_layers: int,
    depth_min: float,
    depth_max: float,
    max_layers: int = 4,
) -> list[int]:
    """Choose candidate causal-band layers plus early layer(s) for mKNN comparison."""
    lo = max(1, round(num_layers * depth_min))
    hi = min(num_layers - 2, round(num_layers * depth_max))
    hi = max(hi, lo)
    band = list(range(lo, hi + 1))
    if len(band) > max_layers:
        step = max(1, len(band) // max_layers)
        band = band[::step][:max_layers]
    return band


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _hf_token_arg() -> str | bool:
    """Use explicit HF_TOKEN if set, else anonymous access (avoids expired local cache tokens)."""
    explicit = os.environ.get("HF_TOKEN")
    return explicit if explicit else False


@torch.no_grad()
def run_offline_build(
    config: BuildConfig,
    facts_override: Sequence[FactRecord] | None = None,
    summaries_override: Sequence[SummaryRecord] | None = None,
    backbone_override: tuple[nn.Module, Any] | None = None,
    donor_loaders_override: dict[str, tuple[nn.Module, Any]] | None = None,
    max_eval_swaps_val: int = 24,
) -> dict[str, Any]:
    """Execute the full zero-backprop sequential offline assembly pipeline.

    Supports optional in-memory model overrides for fast deterministic CI unit tests
    while exercising the exact same math, pruning, grafting, auditing, and packaging code.
    """
    config.validate()
    device = resolve_device(config.device)
    model_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32

    facts = list(facts_override) if facts_override is not None else load_facts()
    summaries = list(summaries_override) if summaries_override is not None else load_summaries()
    assert_disjoint_summaries(summaries)
    splits: FactSplits = split_facts_by_subject(facts, seed=config.seed)
    assert_disjoint_splits(splits, max_calibration=config.max_calibration_examples)

    # Deduplicated ordered held-out entities to index in the embedded 256D key-bank
    entity_fact_by_name: dict[str, FactRecord] = {}
    for f in splits.held_out_indexed:
        norm = f.subject.strip().lower()
        if norm not in entity_fact_by_name:
            entity_fact_by_name[norm] = f
    indexed_facts: list[FactRecord] = list(entity_fact_by_name.values())
    entity_names: list[str] = [f.subject for f in indexed_facts]

    # 1. Load compact instruct backbone
    hf_token = _hf_token_arg()
    if backbone_override is not None:
        backbone, tokenizer = backbone_override
        backbone = backbone.to(device)
    else:
        print(f"[1/6] Loading anchor backbone {config.backbone_id} on {device}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(config.backbone_id, token=hf_token)
        backbone = AutoModelForCausalLM.from_pretrained(
            config.backbone_id,
            dtype=model_dtype,
            token=hf_token,
        ).to(device)
    backbone.eval()

    # Record unmodified backbone baseline metrics before closed-form trimming (for R10)
    from platos_key.evaluate import evaluate_backbone_snapshot

    print("[2/6] Evaluating unmodified source backbone baseline (R10)...", flush=True)
    unmodified_baseline = evaluate_backbone_snapshot(
        model=backbone,
        tokenizer=tokenizer,
        splits=splits,
        summaries=summaries,
        device=device,
        label="unmodified_source_backbone",
    )

    # 2. Closed-form backbone compression (Wanda FFN channel trim keeps 100% of layers intact)
    cal_texts = [s.passage for s in summaries if s.split == "calibration"] + [
        f.direct_prompt() for f in splits.calibration[:48]
    ]
    if config.compression_mode == "wanda_ffn":
        print(
            f"[3/6] Closed-form Wanda FFN trimming toward <= {config.target_backbone_params:,} params "
            "(preserving all Transformer layers)...",
            flush=True,
        )
        compression_report: CompressionReport = prune_ffn_wanda_closed_form(
            model=backbone,
            tokenizer=tokenizer,
            calibration_texts=cal_texts,
            target_backbone_params=config.target_backbone_params,
            device=device,
        )
    else:
        print(
            f"[3/6] Computing Block-Influence & trimming {config.num_layers_to_prune} layers...",
            flush=True,
        )
        bi_scores = compute_block_influence(
            model=backbone,
            tokenizer=tokenizer,
            calibration_texts=cal_texts,
            device=device,
        )
        pruned_indices = select_layers_to_prune(
            bi_scores=bi_scores,
            num_layers_to_prune=config.num_layers_to_prune,
            protect_first=config.protect_first_layers,
            protect_last=config.protect_last_layers,
            causal_depth_range=(config.causal_depth_min, config.causal_depth_max),
        )
        compression_report = prune_layers_closed_form(
            model=backbone,
            pruned_indices=pruned_indices,
            bi_scores=bi_scores,
        )

    # 3. Extract recipient hidden states once across candidate causal + early (mKNN) layers
    num_rec_layers = len(get_transformer_layers(backbone))
    rec_causal_layers = _candidate_layer_indices(
        num_rec_layers, config.causal_depth_min, config.causal_depth_max, max_layers=4
    )
    rec_early_layers = [0, 1] if num_rec_layers >= 3 else [0]
    rec_all_layers = sorted(set(rec_causal_layers) | set(rec_early_layers))

    rec_cal_acts, rec_cal_valid = extract_subject_activations(
        backbone, tokenizer, splits.calibration, rec_all_layers, device
    )
    rec_val_acts, rec_val_valid = extract_subject_activations(
        backbone, tokenizer, splits.validation, rec_all_layers, device
    )
    cal_valid_set = {orig_i: pos for pos, orig_i in enumerate(rec_cal_valid)}
    val_valid_set = {orig_i: pos for pos, orig_i in enumerate(rec_val_valid)}

    # 4. Sequential single-donor loop inside TemporaryDonorCache (strict <= 5 GiB temp disk)
    cache_mgr = TemporaryDonorCache(
        cache_root=config.temp_cache_root,
        max_bytes=config.max_temp_disk_bytes,
    )

    donor_entries: list[DonorAlignmentEntry] = []
    donor_key_bank: dict[str, torch.Tensor] = {}
    donor_key_bank_mknn: dict[str, torch.Tensor] = {}
    donor_layer_votes: dict[int, float] = {}
    donor_mknn_layer_votes: dict[int, float] = {}
    donor_cal_cache_for_best_layer: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
    donor_mknn_cal_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
    donor_indexed_raw_cache: dict[str, torch.Tensor] = {}
    donor_mknn_indexed_raw_cache: dict[str, torch.Tensor] = {}
    graft_artifact_info: dict[str, Any] | None = None
    best_graft_payload: tuple[int, int, torch.Tensor, torch.Tensor, ProcrustesMap] | None = None
    best_graft_score: float = -1.0

    for donor_idx, donor_spec in enumerate(config.donors, start=1):
        print(
            f"[4/6] Sequential donor {donor_idx}/{len(config.donors)}: "
            f"{donor_spec.name} ({donor_spec.model_id})...",
            flush=True,
        )
        with cache_mgr.acquire(donor_spec.name) as donor_cache_dir:
            if donor_loaders_override and donor_spec.name in donor_loaders_override:
                donor_model, donor_tok = donor_loaders_override[donor_spec.name]
                donor_model = donor_model.to(device)
            else:
                donor_tok = AutoTokenizer.from_pretrained(
                    donor_spec.model_id,
                    cache_dir=str(donor_cache_dir),
                    token=hf_token,
                )
                donor_model = AutoModelForCausalLM.from_pretrained(
                    donor_spec.model_id,
                    cache_dir=str(donor_cache_dir),
                    dtype=model_dtype,
                    token=hf_token,
                ).to(device)
                cache_mgr.check_budget()
            donor_model.eval()

            num_donor_layers = len(get_transformer_layers(donor_model))
            donor_causal_layers = _candidate_layer_indices(
                num_donor_layers, config.causal_depth_min, config.causal_depth_max, max_layers=3
            )
            donor_early_layers = [0, 1] if num_donor_layers >= 3 else [0]
            donor_all_layers = sorted(set(donor_causal_layers) | set(donor_early_layers))

            d_cal_acts, d_cal_valid = extract_subject_activations(
                donor_model, donor_tok, splits.calibration, donor_all_layers, device
            )
            d_val_acts, d_val_valid = extract_subject_activations(
                donor_model, donor_tok, splits.validation, donor_all_layers, device
            )
            d_idx_acts, d_idx_valid = extract_subject_activations(
                donor_model, donor_tok, indexed_facts, donor_all_layers, device
            )

            # Align common valid indices between donor and recipient
            cal_pairs = [
                (d_pos, cal_valid_set[orig_i])
                for d_pos, orig_i in enumerate(d_cal_valid)
                if orig_i in cal_valid_set
            ]
            val_pairs = [
                (d_pos, val_valid_set[orig_i], orig_i)
                for d_pos, orig_i in enumerate(d_val_valid)
                if orig_i in val_valid_set
            ]
            d_cal_idx = [p[0] for p in cal_pairs]
            r_cal_idx = [p[1] for p in cal_pairs]
            d_val_idx = [p[0] for p in val_pairs]
            r_val_idx = [p[1] for p in val_pairs]
            common_val_facts = [splits.validation[p[2]] for p in val_pairs]

            # 4a. Find mKNN-selected layer pair across ALL candidate layers (including early)
            best_mknn = -1.0
            best_mknn_pair = (donor_early_layers[0], rec_early_layers[0])
            for dl in donor_all_layers:
                for rl in rec_all_layers:
                    score = compute_mknn(
                        d_cal_acts[dl][d_cal_idx],
                        rec_cal_acts[rl][r_cal_idx],
                        k=config.mknn_k,
                    )
                    if score > best_mknn:
                        best_mknn = score
                        best_mknn_pair = (dl, rl)

            # 4b. Find causally validated layer pair in 22-38% depth via validation transfer
            best_causal_acc = -1.0
            best_causal_cos = -2.0
            best_causal_pair = (donor_causal_layers[0], rec_causal_layers[0])
            best_bundle: tuple[PCABasis, PCABasis, ProcrustesMap] | None = None

            for dl in donor_causal_layers:
                za_cal = d_cal_acts[dl][d_cal_idx]
                za_val = d_val_acts[dl][d_val_idx]
                for rl in rec_causal_layers:
                    zb_cal = rec_cal_acts[rl][r_cal_idx]
                    zb_val = rec_val_acts[rl][r_val_idx]
                    pca_a, pca_b, pmap = fit_subspace_procrustes(
                        za_cal, zb_cal, subspace_dim=config.subspace_dim, scale_mode="frobenius", seed=config.seed
                    )
                    swap_acc = score_causal_swap_transfer(
                        recipient_model=backbone,
                        recipient_tokenizer=tokenizer,
                        val_facts=common_val_facts,
                        donor_val_acts=za_val,
                        pca_a=pca_a,
                        pca_b=pca_b,
                        pmap=pmap,
                        recipient_layer_idx=rl,
                        device=device,
                        max_swaps=max_eval_swaps_val,
                    )
                    pred_val = pca_b.reconstruct(pmap.transform(pca_a.project(za_val)))
                    val_cos = float(
                        torch.nn.functional.cosine_similarity(pred_val, zb_val, dim=-1).mean().item()
                    )
                    if (swap_acc > best_causal_acc) or (
                        swap_acc == best_causal_acc and val_cos > best_causal_cos
                    ):
                        best_causal_acc = swap_acc
                        best_causal_cos = val_cos
                        best_causal_pair = (dl, rl)
                        best_bundle = (pca_a, pca_b, pmap)

            assert best_bundle is not None
            dl_best, rl_best = best_causal_pair
            dl_mknn, rl_mknn = best_mknn_pair
            donor_layer_votes[rl_best] = donor_layer_votes.get(rl_best, 0.0) + max(best_causal_acc, 0.05)
            donor_mknn_layer_votes[rl_mknn] = donor_mknn_layer_votes.get(rl_mknn, 0.0) + max(best_mknn, 0.05)

            # Save compact raw donor activations at best causal & mKNN layers for shared finalization
            donor_cal_cache_for_best_layer[donor_spec.name] = (
                d_cal_acts[dl_best][d_cal_idx],
                torch.tensor(r_cal_idx, dtype=torch.long),
                dl_best,
            )
            donor_mknn_cal_cache[donor_spec.name] = (
                d_cal_acts[dl_mknn][d_cal_idx],
                torch.tensor(r_cal_idx, dtype=torch.long),
                dl_mknn,
            )

            # Build full indexed entity matrix at dl_best & dl_mknn
            d_dim = int(d_cal_acts[dl_best].shape[1])
            idx_pos_map = {orig_i: pos for pos, orig_i in enumerate(d_idx_valid)}
            idx_matrix = torch.zeros((len(indexed_facts), d_dim), dtype=torch.float32)
            idx_matrix_mknn = torch.zeros((len(indexed_facts), d_dim), dtype=torch.float32)
            for ent_i in range(len(indexed_facts)):
                if ent_i in idx_pos_map:
                    pos = idx_pos_map[ent_i]
                    idx_matrix[ent_i] = d_idx_acts[dl_best][pos]
                    idx_matrix_mknn[ent_i] = d_idx_acts[dl_mknn][pos]
            donor_indexed_raw_cache[donor_spec.name] = idx_matrix
            donor_mknn_indexed_raw_cache[donor_spec.name] = idx_matrix_mknn

            # Extract compact donor MLP down_proj subspace for Approach A comparison (best donor)
            if best_causal_acc > best_graft_score or (
                best_causal_acc == best_graft_score and best_graft_payload is None
            ):
                donor_layers = get_transformer_layers(donor_model)
                donor_u, donor_s = extract_donor_mlp_subspace(
                    donor_layers[dl_best], rank=config.graft_rank
                )
                full_pmap = fit_procrustes(
                    d_cal_acts[dl_best][d_cal_idx],
                    rec_cal_acts[rl_best][r_cal_idx],
                    scale_mode="frobenius",
                    seed=config.seed,
                )
                best_graft_payload = (rl_best, dl_best, donor_u, donor_s, full_pmap)
                best_graft_score = best_causal_acc

            # Record preliminary entry (Procrustes & mKNN maps finalized at shared recipient layers below)
            donor_entries.append(
                DonorAlignmentEntry(
                    donor_name=donor_spec.name,
                    family=donor_spec.family,
                    donor_layer_idx=dl_best,
                    recipient_layer_idx=rl_best,
                    mknn_donor_layer_idx=dl_mknn,
                    mknn_recipient_layer_idx=rl_mknn,
                    validation_transfer_acc=best_causal_acc,
                    mknn_peak_score=best_mknn,
                    procrustes_frobenius=best_bundle[2],
                    procrustes_least_squares=best_bundle[2],
                    procrustes_random=best_bundle[2],
                    procrustes_shuffled=best_bundle[2],
                    procrustes_mknn=None,
                    recipient_pca_mknn=None,
                )
            )

            # Release donor from RAM/VRAM before TemporaryDonorCache deletes it from disk
            del donor_model, donor_tok, d_cal_acts, d_val_acts, d_idx_acts
            _clear_memory(device)

    # Verify zero donor cache files remain on disk (R2, R6)
    cache_mgr.assert_clean()

    # 5. Finalize shared causal & mKNN recipient layers + canonical 256D Procrustes maps
    shared_rec_layer = max(donor_layer_votes.items(), key=lambda kv: kv[1])[0]
    shared_mknn_rec_layer = max(donor_mknn_layer_votes.items(), key=lambda kv: kv[1])[0]
    recipient_pca = fit_pca(rec_cal_acts[shared_rec_layer], rank=config.subspace_dim)
    recipient_pca_mknn = fit_pca(rec_cal_acts[shared_mknn_rec_layer], rank=config.subspace_dim)

    finalized_donors: list[DonorAlignmentEntry] = []
    for entry in donor_entries:
        za_cal, r_idx_tensor, dl_best = donor_cal_cache_for_best_layer[entry.donor_name]
        zb_cal_shared = rec_cal_acts[shared_rec_layer][r_idx_tensor]
        pca_a = fit_pca(za_cal, rank=config.subspace_dim)
        ca_cal = pca_a.project(za_cal)
        cb_cal = recipient_pca.project(zb_cal_shared)

        pmap_frob = fit_procrustes(ca_cal, cb_cal, scale_mode="frobenius", seed=config.seed)
        pmap_ls = fit_procrustes(ca_cal, cb_cal, scale_mode="least_squares", seed=config.seed)
        pmap_rand = fit_procrustes(ca_cal, cb_cal, scale_mode="random_orthogonal", seed=config.seed)
        pmap_shuf = fit_procrustes(ca_cal, cb_cal, scale_mode="shuffled", seed=config.seed)

        # Fit mKNN-layer map into the SAME shared recipient_pca_mknn basis across all donors
        za_mknn_cal, r_mknn_idx_tensor, dl_mknn = donor_mknn_cal_cache[entry.donor_name]
        zb_mknn_shared = rec_cal_acts[shared_mknn_rec_layer][r_mknn_idx_tensor]
        pca_a_mknn = fit_pca(za_mknn_cal, rank=config.subspace_dim)
        pmap_mknn = fit_procrustes(
            pca_a_mknn.project(za_mknn_cal),
            recipient_pca_mknn.project(zb_mknn_shared),
            scale_mode="frobenius",
            seed=config.seed,
        )

        # Store ONLY compressed 256D FP16 donor subject keys (never answers)
        raw_idx_mat = donor_indexed_raw_cache[entry.donor_name]
        donor_key_bank[entry.donor_name] = pca_a.project(raw_idx_mat).to(torch.float16)
        donor_key_bank_mknn[entry.donor_name] = pca_a_mknn.project(
            donor_mknn_indexed_raw_cache[entry.donor_name]
        ).to(torch.float16)

        finalized_donors.append(
            DonorAlignmentEntry(
                donor_name=entry.donor_name,
                family=entry.family,
                donor_layer_idx=dl_best,
                recipient_layer_idx=shared_rec_layer,
                mknn_donor_layer_idx=dl_mknn,
                mknn_recipient_layer_idx=shared_mknn_rec_layer,
                validation_transfer_acc=entry.validation_transfer_acc,
                mknn_peak_score=entry.mknn_peak_score,
                procrustes_frobenius=pmap_frob,
                procrustes_least_squares=pmap_ls,
                procrustes_random=pmap_rand,
                procrustes_shuffled=pmap_shuf,
                procrustes_mknn=pmap_mknn,
                recipient_pca_mknn=recipient_pca_mknn,
            )
        )

    platos_module = PlatosKeyModule(
        recipient_pca=recipient_pca,
        target_layer_idx=shared_rec_layer,
        donors=finalized_donors,
        entity_names=entity_names,
        donor_key_bank=donor_key_bank,
        donor_key_bank_mknn=donor_key_bank_mknn,
        injection_alpha=config.injection_alpha,
        preserve_orthogonal=False,
    )

    # 6. Build mandatory Approach A weight-grafted comparison artifact (F1, R10)
    output_dir = Path(config.output_dir)
    approach_a_dir = output_dir / "approach_a_weight_grafted"
    if best_graft_payload is not None:
        rl_g, dl_g, donor_u, donor_s, full_pmap = best_graft_payload
        grafted_model = copy.deepcopy(backbone)
        graft_report: WeightGraftReport = apply_procrustes_weight_graft(
            recipient_model=grafted_model,
            recipient_layer_idx=rl_g,
            donor_layer_idx=dl_g,
            donor_u=donor_u,
            donor_s=donor_s,
            full_procrustes=full_pmap,
            graft_alpha=config.graft_alpha,
        )
        graft_audit = audit_package_parameters(
            grafted_model, max_allowed_params=config.max_total_params
        )
        assert_within_param_budget(graft_audit)
        approach_a_dir.mkdir(parents=True, exist_ok=True)
        grafted_model.save_pretrained(approach_a_dir, safe_serialization=True)
        tokenizer.save_pretrained(approach_a_dir)
        graft_artifact_info = {
            "path": "approach_a_weight_grafted",
            "recipient_layer_idx": graft_report.recipient_layer_idx,
            "donor_layer_idx": graft_report.donor_layer_idx,
            "graft_rank": graft_report.graft_rank,
            "graft_alpha": graft_report.graft_alpha,
            "delta_frobenius_norm": graft_report.delta_frobenius_norm,
            "target_frobenius_norm": graft_report.target_frobenius_norm,
            "total_params": graft_audit.total_params,
        }
        del grafted_model
        _clear_memory(device)

    # 7. Save self-contained <=130M primary package with full telemetry
    manifest_extra = {
        "backbone_id": config.backbone_id,
        "subspace_dim": config.subspace_dim,
        "seed": config.seed,
        "zero_backprop_verified": True,
        "splits": {
            "calibration_facts": len(splits.calibration),
            "validation_facts": len(splits.validation),
            "held_out_indexed_facts": len(splits.held_out_indexed),
            "indexed_unique_entities": len(entity_names),
        },
        "compression": {
            "method": compression_report.method,
            "original_num_layers": compression_report.original_num_layers,
            "pruned_layer_indices": list(compression_report.pruned_layer_indices),
            "final_num_layers": compression_report.final_num_layers,
            "original_intermediate_size": compression_report.original_intermediate_size,
            "final_intermediate_size": compression_report.final_intermediate_size,
            "original_params": compression_report.original_params,
            "compressed_params": compression_report.compressed_params,
        },
        "confidence_gate_threshold": config.confidence_gate_threshold,
        "disk_telemetry": {
            "peak_temp_disk_bytes": cache_mgr.peak_bytes,
            "peak_temp_disk_gib": round(cache_mgr.peak_bytes / (1024**3), 4),
            "max_temp_disk_bytes": config.max_temp_disk_bytes,
            "donor_peaks_bytes": cache_mgr.donor_peaks,
        },
        "unmodified_source_baseline": unmodified_baseline,
        "approach_a_weight_grafted": graft_artifact_info,
    }

    audit: ParameterAudit = save_platos_key_package(
        output_dir=output_dir,
        backbone_model=backbone,
        tokenizer=tokenizer,
        platos_module=platos_module,
        manifest_extra=manifest_extra,
        max_allowed_params=config.max_total_params,
    )

    return {
        "output_dir": str(output_dir),
        "parameter_audit": audit.to_dict(),
        "disk_telemetry": manifest_extra["disk_telemetry"],
        "compression": manifest_extra["compression"],
        "approach_a_weight_grafted": graft_artifact_info,
    }
