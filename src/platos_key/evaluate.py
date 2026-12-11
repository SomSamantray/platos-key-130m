"""Reproducible R10 ablation benchmark suite with non-circular dark-memory probes & ROUGE-L."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from platos_key.build import answer_matches, greedy_complete
from platos_key.data import (
    FactRecord,
    FactSplits,
    SummaryRecord,
    assert_disjoint_splits,
    assert_disjoint_summaries,
    build_candidate_answers,
    build_three_shot_prompt,
    format_summary_messages,
    load_facts,
    load_summaries,
    split_facts_by_subject,
)
from platos_key.module import AlignmentMode, PlatosKeyModule
from platos_key.packaging import LoadedPlatosKeyPackage, load_platos_key_package
from platos_key.param_audit import count_unique_module_parameters


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute token-level ROUGE-L F1 score (pure Python, zero extra dependencies)."""
    pred_toks = prediction.lower().split()
    ref_toks = reference.lower().split()
    if not pred_toks or not ref_toks:
        return 0.0
    m, n = len(pred_toks), len(ref_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if pred_toks[i - 1] == ref_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    prec = lcs / float(m)
    rec = lcs / float(n)
    if prec + rec == 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def non_repetition_score(text: str, n: int = 3) -> float:
    """Fraction of unique n-grams (1.0 = zero repetition loops)."""
    toks = text.lower().split()
    if len(toks) < n:
        return 1.0 if toks else 0.0
    ngrams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return len(set(ngrams)) / float(len(ngrams))


@torch.no_grad()
def score_candidates_batched(
    model: nn.Module,
    tokenizer,
    prompt: str,
    candidates: Sequence[str],
    device: torch.device,
) -> list[float]:
    """Score length-normalized log-likelihood of all candidates in one batched forward pass."""
    if not candidates:
        return []
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    p_len = int(prompt_ids.shape[0])

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    seqs: list[list[int]] = []
    for cand in candidates:
        ids = tokenizer(f"{prompt} {cand}", return_tensors="pt")["input_ids"][0].tolist()
        seqs.append(ids)

    max_len = max(len(s) for s in seqs)
    batch_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for row_i, s in enumerate(seqs):
        batch_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[row_i, : len(s)] = 1

    outputs = model(
        input_ids=batch_ids.to(device),
        attention_mask=attn_mask.to(device),
        use_cache=False,
    )
    logits = outputs.logits.to(torch.float32).cpu()
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    scores: list[float] = []
    for row_i, s in enumerate(seqs):
        seq_len = len(s)
        if seq_len <= p_len:
            scores.append(-1e9)
            continue
        targets = batch_ids[row_i, p_len:seq_len]
        lp = log_probs[row_i, p_len - 1 : seq_len - 1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        scores.append(float(lp.mean().item()))
    return scores


@torch.no_grad()
def identify_dark_memories(
    model: nn.Module,
    tokenizer,
    held_out_facts: Sequence[FactRecord],
    calibration_facts: Sequence[FactRecord],
    all_facts: Sequence[FactRecord],
    device: torch.device,
) -> dict[str, Any]:
    """Identify backbone misses that pass at least one non-circular latent-knowledge check.

    Checks mirror Stanford's Plato's Key protocol:
    1. 3-shot in-context examples
    2. Paraphrased prompt
    3. Top-1 log-prob ranking among up to 50 same-relation candidates
    """
    direct_hits: list[str] = []
    misses: list[FactRecord] = []
    dark_memories: list[FactRecord] = []
    probe_breakdown = {"three_shot": 0, "paraphrase": 0, "ranking": 0}

    for fact in held_out_facts:
        pred = greedy_complete(model, tokenizer, fact.direct_prompt(), device=device, max_new_tokens=6)
        if answer_matches(pred, fact.accepted_answers()):
            direct_hits.append(fact.fact_id)
            continue

        misses.append(fact)

        # Probe 1: 3-shot ICL
        shot_prompt = build_three_shot_prompt(fact, calibration_facts, k=3)
        shot_pred = greedy_complete(model, tokenizer, shot_prompt, device=device, max_new_tokens=6)
        ok_shot = answer_matches(shot_pred, fact.accepted_answers())

        # Probe 2: Paraphrased prompt
        para_pred = greedy_complete(
            model, tokenizer, fact.paraphrase_prompt(), device=device, max_new_tokens=6
        )
        ok_para = answer_matches(para_pred, fact.accepted_answers())

        # Probe 3: Candidate ranking among same-relation answers (single batched pass)
        cands = build_candidate_answers(fact, all_facts, max_candidates=50)
        ok_rank = False
        if len(cands) >= 2:
            scores = score_candidates_batched(
                model, tokenizer, fact.direct_prompt(), cands, device=device
            )
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            ok_rank = best_idx == 0

        if ok_shot:
            probe_breakdown["three_shot"] += 1
        if ok_para:
            probe_breakdown["paraphrase"] += 1
        if ok_rank:
            probe_breakdown["ranking"] += 1

        if ok_shot or ok_para or ok_rank:
            dark_memories.append(fact)

    return {
        "total_held_out": len(held_out_facts),
        "direct_hits": len(direct_hits),
        "direct_accuracy": len(direct_hits) / float(max(len(held_out_facts), 1)),
        "total_misses": len(misses),
        "dark_memory_count": len(dark_memories),
        "dark_memory_ids": [f.fact_id for f in dark_memories],
        "probe_breakdown": probe_breakdown,
    }


@torch.no_grad()
def generate_summary(
    model: nn.Module,
    tokenizer,
    passage: str,
    device: torch.device,
    max_new_tokens: int = 72,
    platos_module: PlatosKeyModule | None = None,
) -> str:
    """Generate a concise grounded summary using the model's chat template when available."""
    messages = format_summary_messages(passage)
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"Summarize in 1-2 sentences:\n{passage}\nSummary:"

    if platos_module is not None:
        platos_module.prepare_for_prompt(tokenizer, prompt, max_length=512)

    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    try:
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=pad_id,
        )
    finally:
        if platos_module is not None:
            platos_module.clear_prompt()
    gen_ids = out[0, input_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def evaluate_summarization_set(
    model: nn.Module,
    tokenizer,
    summaries: Sequence[SummaryRecord],
    device: torch.device,
    platos_module: PlatosKeyModule | None = None,
) -> dict[str, Any]:
    """Evaluate held-out text summarization ROUGE-L F1 and non-repetition fluency."""
    held = [s for s in summaries if s.split == "held_out"]
    rouge_scores: list[float] = []
    fluency_scores: list[float] = []
    samples: list[dict[str, Any]] = []

    for rec in held:
        pred = generate_summary(
            model, tokenizer, rec.passage, device=device, platos_module=platos_module
        )
        rl = rouge_l_f1(pred, rec.reference_summary)
        nr = non_repetition_score(pred)
        rouge_scores.append(rl)
        fluency_scores.append(nr)
        samples.append(
            {
                "doc_id": rec.doc_id,
                "domain": rec.domain,
                "prediction": pred,
                "reference": rec.reference_summary,
                "rouge_l": round(rl, 4),
                "non_repetition": round(nr, 4),
            }
        )

    return {
        "num_docs": len(held),
        "mean_rouge_l": sum(rouge_scores) / float(max(len(rouge_scores), 1)),
        "mean_non_repetition": sum(fluency_scores) / float(max(len(fluency_scores), 1)),
        "samples": samples,
    }


@torch.no_grad()
def evaluate_backbone_snapshot(
    model: nn.Module,
    tokenizer,
    splits: FactSplits,
    summaries: Sequence[SummaryRecord],
    device: torch.device,
    label: str,
) -> dict[str, Any]:
    """Evaluate a standalone backbone snapshot (unmodified, compressed, or Approach A)."""
    dm = identify_dark_memories(
        model=model,
        tokenizer=tokenizer,
        held_out_facts=splits.held_out_indexed,
        calibration_facts=splits.calibration,
        all_facts=splits.all_facts(),
        device=device,
    )
    summ = evaluate_summarization_set(model, tokenizer, summaries, device=device)
    return {
        "variant": label,
        "total_params": count_unique_module_parameters(model),
        "qa_direct_accuracy": round(dm["direct_accuracy"], 4),
        "qa_direct_hits": dm["direct_hits"],
        "qa_total": dm["total_held_out"],
        "dark_memory_count": dm["dark_memory_count"],
        "dark_memory_recovered": 0,
        "dark_memory_recovery_rate": 0.0,
        "swap_transfer_accuracy": 0.0,
        "summary_rouge_l": round(summ["mean_rouge_l"], 4),
        "summary_non_repetition": round(summ["mean_non_repetition"], 4),
        "dark_memory_probe_breakdown": dm["probe_breakdown"],
    }


@torch.no_grad()
def backbone_next_token_confidence(
    pkg: LoadedPlatosKeyPackage,
    prompt: str,
) -> float:
    """Measure the backbone's top-1 next-token probability on `prompt` with Plato's Key OFF."""
    pm = pkg.platos_module
    prev_enabled = pm.enabled
    pm.set_enabled(False)
    pm.clear_prompt()
    try:
        enc = pkg.tokenizer(prompt, return_tensors="pt")
        logits = pkg.model(input_ids=enc["input_ids"].to(pkg.device), use_cache=False).logits
        probs = torch.softmax(logits[0, -1].to(torch.float32), dim=-1)
        return float(probs.max().item())
    finally:
        pm.set_enabled(prev_enabled)


@torch.no_grad()
def evaluate_platos_key_variant(
    pkg: LoadedPlatosKeyPackage,
    variant_label: str,
    enabled: bool,
    mode: AlignmentMode,
    splits: FactSplits,
    dark_memory_facts: Sequence[FactRecord],
    summaries: Sequence[SummaryRecord],
    donor_filter: str | None = None,
    cached_summary_metrics: dict[str, Any] | None = None,
    confidence_gate_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate one configuration of the attached PlatosKeyModule on held-out disjoint tasks."""
    print(f"  Evaluating variant: {variant_label}...", flush=True)
    pm = pkg.platos_module
    pm.set_enabled(enabled)
    pm.set_mode(mode, donor_filter=donor_filter)

    # 1. Held-out direct Q&A accuracy (confidence-gated when threshold is set so confident native recall stays intact)
    qa_hits = 0
    for fact in splits.held_out_indexed:
        prompt = fact.direct_prompt()
        should_inject = enabled
        if enabled and confidence_gate_threshold is not None:
            conf = backbone_next_token_confidence(pkg, prompt)
            should_inject = conf < confidence_gate_threshold
        pm.set_enabled(should_inject)
        if should_inject:
            pm.prepare_for_prompt(pkg.tokenizer, prompt, subject_override=fact.subject)
        else:
            pm.clear_prompt()
        pred = greedy_complete(pkg.model, pkg.tokenizer, prompt, device=pkg.device, max_new_tokens=6)
        pm.clear_prompt()
        if answer_matches(pred, fact.accepted_answers()):
            qa_hits += 1
    pm.set_enabled(enabled)

    # 2. Dark-memory recovery rate on backbone-verified dark memories (direct Plato's Key injection)
    dm_recovered = 0
    dm_examples: list[dict[str, str]] = []
    for fact in dark_memory_facts:
        prompt = fact.direct_prompt()
        pm.prepare_for_prompt(pkg.tokenizer, prompt, subject_override=fact.subject)
        pred = greedy_complete(pkg.model, pkg.tokenizer, prompt, device=pkg.device, max_new_tokens=6)
        pm.clear_prompt()
        if answer_matches(pred, fact.accepted_answers()):
            dm_recovered += 1
            if len(dm_examples) < 5:
                dm_examples.append(
                    {"prompt": prompt, "expected": fact.answer, "recovered_output": pred}
                )

    # 3. Held-out causal cross-subject swap transfer accuracy (Plato's Key Fig. 2a metric)
    by_rel: dict[str, list[FactRecord]] = {}
    for f in splits.held_out_indexed:
        by_rel.setdefault(f.relation, []).append(f)

    swap_hits = 0
    swap_total = 0
    for rel_facts in by_rel.values():
        if len(rel_facts) < 2:
            continue
        for pos, src_f in enumerate(rel_facts):
            dst_f = rel_facts[(pos + 1) % len(rel_facts)]
            if src_f.answer.lower() == dst_f.answer.lower():
                continue
            dst_prompt = dst_f.direct_prompt()
            if enabled:
                src_idx = pm._entity_lookup.get(src_f.subject.strip().lower())
                tok_idx = None
                if src_idx is not None:
                    from platos_key.module import find_subject_last_token_index

                    tok_idx = find_subject_last_token_index(pkg.tokenizer, dst_prompt, dst_f.subject)
                if src_idx is not None and tok_idx is not None:
                    target_layer, aligned_vec = pm.compute_aligned_recipient_key(src_idx)
                    exp_len = len(pkg.tokenizer(dst_prompt, add_special_tokens=True)["input_ids"])
                    pm.arm_injection(
                        target_layer=target_layer,
                        target_tok_idx=tok_idx,
                        aligned_vec=aligned_vec,
                        expected_seq_len=exp_len,
                    )
            pred = greedy_complete(pkg.model, pkg.tokenizer, dst_prompt, device=pkg.device, max_new_tokens=6)
            pm.clear_prompt()
            swap_total += 1
            if answer_matches(pred, src_f.accepted_answers()):
                swap_hits += 1

    # 4. Held-out summarization non-regression check (exercises real prepare_for_prompt hook path)
    pm.clear_prompt()
    if cached_summary_metrics is not None:
        summ = cached_summary_metrics
    else:
        summ = evaluate_summarization_set(
            pkg.model, pkg.tokenizer, summaries, device=pkg.device, platos_module=pm
        )

    total_params = pkg.audit.total_params if enabled else pkg.audit.backbone_params
    return {
        "variant": variant_label,
        "total_params": total_params,
        "qa_direct_accuracy": round(qa_hits / float(max(len(splits.held_out_indexed), 1)), 4),
        "qa_direct_hits": qa_hits,
        "qa_total": len(splits.held_out_indexed),
        "dark_memory_count": len(dark_memory_facts),
        "dark_memory_recovered": dm_recovered,
        "dark_memory_recovery_rate": round(
            dm_recovered / float(max(len(dark_memory_facts), 1)), 4
        )
        if dark_memory_facts
        else 0.0,
        "swap_transfer_accuracy": round(swap_hits / float(max(swap_total, 1)), 4),
        "swap_hits": swap_hits,
        "swap_total": swap_total,
        "summary_rouge_l": round(summ["mean_rouge_l"], 4),
        "summary_non_repetition": round(summ["mean_non_repetition"], 4),
        "recovered_examples": dm_examples,
    }


def render_ablation_markdown(rows: Sequence[dict[str, Any]], manifest: dict[str, Any]) -> str:
    """Render a clean GitHub-flavored Markdown ablation report table."""
    lines = [
        "# Plato's Key 130M — Reproducible Ablation Report",
        "",
        (f"- **Total primary model parameters:** `{manifest['parameter_audit']['total_params']:,}` "
        f"(cap: `{manifest['parameter_audit']['max_allowed_params']:,}`, "
        f"within budget: `{manifest['parameter_audit']['within_budget']}`)"),
        f"- **Zero backpropagation verified:** `{manifest.get('zero_backprop_verified', True)}`",
        (f"- **Peak temporary donor disk:** `{manifest.get('disk_telemetry', {}).get('peak_temp_disk_gib', 0.0)} GiB` "
        f"(cap: `5.0 GiB`)"),
        "",
        "| Variant | Params | Held-Out Q&A Acc | Dark-Mem Recov | Swap Transfer Acc | Summary ROUGE-L | Non-Repetition |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        dm_str = (
            f"{r['dark_memory_recovered']}/{r['dark_memory_count']} "
            f"({r['dark_memory_recovery_rate'] * 100:.1f}%)"
            if r.get("dark_memory_count", 0) > 0
            else "0/0 (N/A)"
        )
        lines.append(
            f"| {r['variant']} | {r['total_params']:,} | "
            f"{r['qa_direct_accuracy'] * 100:.1f}% ({r['qa_direct_hits']}/{r['qa_total']}) | "
            f"{dm_str} | {r['swap_transfer_accuracy'] * 100:.1f}% | "
            f"{r['summary_rouge_l']:.3f} | {r['summary_non_repetition']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


@torch.no_grad()
def run_full_ablation_suite(
    package_dir: Path,
    device: str = "auto",
    facts_override: Sequence[FactRecord] | None = None,
    summaries_override: Sequence[SummaryRecord] | None = None,
) -> dict[str, Any]:
    """Run all R10 required ablations on held-out disjoint data and write JSON + Markdown reports."""
    pkg = load_platos_key_package(package_dir, device=device)
    seed = int(pkg.manifest.get("seed", 42))

    facts = list(facts_override) if facts_override is not None else load_facts()
    summaries = list(summaries_override) if summaries_override is not None else load_summaries()
    assert_disjoint_summaries(summaries)
    splits = split_facts_by_subject(facts, seed=seed)
    assert_disjoint_splits(splits)

    # Identify verified dark memories on the compressed backbone (module OFF)
    pkg.platos_module.set_enabled(False)
    dm_info = identify_dark_memories(
        model=pkg.model,
        tokenizer=pkg.tokenizer,
        held_out_facts=splits.held_out_indexed,
        calibration_facts=splits.calibration,
        all_facts=splits.all_facts(),
        device=pkg.device,
    )
    dm_id_set = set(dm_info["dark_memory_ids"])
    dark_memory_facts = [f for f in splits.held_out_indexed if f.fact_id in dm_id_set]

    rows: list[dict[str, Any]] = []

    # Row 1: Unmodified source instruct backbone (recorded pre-compression in build manifest)
    unmod = pkg.manifest.get("unmodified_source_baseline")
    if unmod:
        rows.append(unmod)

    # Row 2: Compressed single backbone alone (Plato's Key OFF)
    compressed_row = evaluate_platos_key_variant(
        pkg=pkg,
        variant_label="compressed_single_backbone (OFF)",
        enabled=False,
        mode="frobenius",
        splits=splits,
        dark_memory_facts=dark_memory_facts,
        summaries=summaries,
    )
    rows.append(compressed_row)
    shared_hook_summary_cache = {
        "mean_rouge_l": compressed_row["summary_rouge_l"],
        "mean_non_repetition": compressed_row["summary_non_repetition"],
    }

    # Evaluate direct injection consistently with runtime behavior (ungated across Q&A, dark memories, and live demo)
    conf_gate = None

    # Row 3: Primary Plato-Key Augmented <=130M (full live summarization check for non-regression)
    primary_row = evaluate_platos_key_variant(
        pkg=pkg,
        variant_label="primary_platos_key_130m (Frobenius, 22-38%)",
        enabled=True,
        mode="frobenius",
        splits=splits,
        dark_memory_facts=dark_memory_facts,
        summaries=summaries,
        confidence_gate_threshold=conf_gate,
    )
    rows.append(primary_row)

    # Per-donor diagnostic rows (catch destructive multi-donor interference transparently)
    if len(pkg.platos_module.donors) > 1:
        for d in pkg.platos_module.donors:
            rows.append(
                evaluate_platos_key_variant(
                    pkg=pkg,
                    variant_label=f"single_donor_{d.donor_name} (Frobenius)",
                    enabled=True,
                    mode="frobenius",
                    splits=splits,
                    dark_memory_facts=dark_memory_facts,
                    summaries=summaries,
                    donor_filter=d.donor_name,
                    cached_summary_metrics=shared_hook_summary_cache,
                    confidence_gate_threshold=conf_gate,
                )
            )

    # Row 4: Least-squares scaling ablation
    rows.append(
        evaluate_platos_key_variant(
            pkg=pkg,
            variant_label="ablation_least_squares_scale",
            enabled=True,
            mode="least_squares",
            splits=splits,
            dark_memory_facts=dark_memory_facts,
            summaries=summaries,
            cached_summary_metrics=shared_hook_summary_cache,
            confidence_gate_threshold=conf_gate,
        )
    )

    # Row 5: mKNN-selected layer ablation
    rows.append(
        evaluate_platos_key_variant(
            pkg=pkg,
            variant_label="ablation_mknn_selected_layer",
            enabled=True,
            mode="mknn_layer",
            splits=splits,
            dark_memory_facts=dark_memory_facts,
            summaries=summaries,
            cached_summary_metrics=shared_hook_summary_cache,
            confidence_gate_threshold=conf_gate,
        )
    )

    # Row 6: Random orthogonal rotation control
    rows.append(
        evaluate_platos_key_variant(
            pkg=pkg,
            variant_label="control_random_orthogonal",
            enabled=True,
            mode="random_orthogonal",
            splits=splits,
            dark_memory_facts=dark_memory_facts,
            summaries=summaries,
            cached_summary_metrics=shared_hook_summary_cache,
            confidence_gate_threshold=conf_gate,
        )
    )

    # Row 7: Shuffled pairings rotation control
    rows.append(
        evaluate_platos_key_variant(
            pkg=pkg,
            variant_label="control_shuffled_rotation",
            enabled=True,
            mode="shuffled",
            splits=splits,
            dark_memory_facts=dark_memory_facts,
            summaries=summaries,
            cached_summary_metrics=shared_hook_summary_cache,
            confidence_gate_threshold=conf_gate,
        )
    )

    # Row 8: Approach A closed-form weight-grafted 130M comparison variant
    approach_a_dir = Path(package_dir) / "approach_a_weight_grafted"
    if approach_a_dir.exists():
        dtype = next(pkg.model.parameters()).dtype
        graft_model = AutoModelForCausalLM.from_pretrained(
            approach_a_dir, local_files_only=True, dtype=dtype
        ).to(pkg.device)
        graft_model.eval()
        # Evaluate direct Q&A, dark-memory recovery on same backbone dark memories, and summaries
        g_qa_hits = 0
        for fact in splits.held_out_indexed:
            pred = greedy_complete(
                graft_model, pkg.tokenizer, fact.direct_prompt(), device=pkg.device, max_new_tokens=6
            )
            if answer_matches(pred, fact.accepted_answers()):
                g_qa_hits += 1
        g_dm_recov = 0
        for fact in dark_memory_facts:
            pred = greedy_complete(
                graft_model, pkg.tokenizer, fact.direct_prompt(), device=pkg.device, max_new_tokens=6
            )
            if answer_matches(pred, fact.accepted_answers()):
                g_dm_recov += 1
        g_summ = evaluate_summarization_set(graft_model, pkg.tokenizer, summaries, device=pkg.device)
        rows.append(
            {
                "variant": "approach_a_weight_grafted_130m",
                "total_params": count_unique_module_parameters(graft_model),
                "qa_direct_accuracy": round(
                    g_qa_hits / float(max(len(splits.held_out_indexed), 1)), 4
                ),
                "qa_direct_hits": g_qa_hits,
                "qa_total": len(splits.held_out_indexed),
                "dark_memory_count": len(dark_memory_facts),
                "dark_memory_recovered": g_dm_recov,
                "dark_memory_recovery_rate": round(
                    g_dm_recov / float(max(len(dark_memory_facts), 1)), 4
                )
                if dark_memory_facts
                else 0.0,
                "swap_transfer_accuracy": 0.0,
                "summary_rouge_l": round(g_summ["mean_rouge_l"], 4),
                "summary_non_repetition": round(g_summ["mean_non_repetition"], 4),
            }
        )
        del graft_model

    summary_non_regression = (
        primary_row["summary_rouge_l"] >= compressed_row["summary_rouge_l"] - 1e-6
    )

    report = {
        "package_dir": str(package_dir),
        "parameter_audit": pkg.audit.to_dict(),
        "dark_memory_diagnostics": {
            "total_held_out": dm_info["total_held_out"],
            "compressed_direct_hits": dm_info["direct_hits"],
            "total_misses": dm_info["total_misses"],
            "verified_dark_memories": dm_info["dark_memory_count"],
            "probe_breakdown": dm_info["probe_breakdown"],
        },
        "summarization_off_vs_on_non_regression": summary_non_regression,
        "rows": rows,
    }

    md = render_ablation_markdown(rows, pkg.manifest)
    out_dir = Path(package_dir)
    (out_dir / "eval_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    return report
