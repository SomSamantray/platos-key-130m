"""Interactive local demo & scripted side-by-side OFF/ON toggle showcase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from platos_key.build import greedy_complete
from platos_key.data import (
    format_edit_messages,
    format_qa_messages,
    load_facts,
    load_summaries,
    split_facts_by_subject,
)
from platos_key.evaluate import generate_summary
from platos_key.packaging import LoadedPlatosKeyPackage, load_platos_key_package


@torch.no_grad()
def run_chat_generation(
    pkg: LoadedPlatosKeyPackage,
    messages: list[dict[str, str]],
    max_new_tokens: int = 96,
    enable_platos: bool = True,
) -> tuple[str, str | None]:
    """Run one chat-templated generation with Plato's Key toggled OFF or ON without reload."""
    pkg.platos_module.set_enabled(enable_platos)
    if hasattr(pkg.tokenizer, "apply_chat_template") and getattr(pkg.tokenizer, "chat_template", None):
        prompt = pkg.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = "\n".join(m["content"] for m in messages)

    matched = pkg.platos_module.prepare_for_prompt(pkg.tokenizer, prompt, max_length=512)
    enc = pkg.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc["input_ids"].to(pkg.device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(pkg.device)

    pad_id = pkg.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = pkg.tokenizer.eos_token_id

    out = pkg.model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=pad_id,
    )
    pkg.platos_module.clear_prompt()
    text = pkg.tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
    return text, (matched.entity_key if matched else None)


@torch.no_grad()
def compare_off_vs_on_completion(
    pkg: LoadedPlatosKeyPackage,
    prompt: str,
    subject_override: str | None = None,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    """Run the exact same completion prompt OFF then ON without reloading the backbone."""
    prev_enabled = pkg.platos_module.enabled
    try:
        pkg.platos_module.set_enabled(False)
        pkg.platos_module.clear_prompt()
        out_off = greedy_complete(
            pkg.model, pkg.tokenizer, prompt, device=pkg.device, max_new_tokens=max_new_tokens
        )

        pkg.platos_module.set_enabled(True)
        matched = pkg.platos_module.prepare_for_prompt(
            pkg.tokenizer, prompt, subject_override=subject_override
        )
        out_on = greedy_complete(
            pkg.model, pkg.tokenizer, prompt, device=pkg.device, max_new_tokens=max_new_tokens
        )
        pkg.platos_module.clear_prompt()
    finally:
        pkg.platos_module.set_enabled(prev_enabled)
        pkg.platos_module.clear_prompt()

    return {
        "prompt": prompt,
        "matched_entity": matched.entity_key if matched else None,
        "output_off": out_off,
        "output_on": out_on,
    }


def run_showcase(package_dir: Path, device: str = "auto") -> dict[str, Any]:
    """Run a clean scripted live demo covering Q&A, OFF/ON toggle, summarization, and editing."""
    pkg = load_platos_key_package(package_dir, device=device)
    audit = pkg.audit

    print("=" * 72)
    print("Plato's Key <=130M Zero-Backprop LLM — Live Demo Showcase")
    print("=" * 72)
    print(
        f"Loaded offline from: {package_dir}\n"
        f"Total parameters:    {audit.total_params:,} / {audit.max_allowed_params:,} "
        f"(backbone={audit.backbone_params:,}, maps={audit.alignment_map_params:,}, "
        f"256D key-bank={audit.key_bank_params:,})\n"
        f"Indexed entities:    {len(pkg.platos_module.entity_names)} "
        f"(donors aligned: {[d.donor_name for d in pkg.platos_module.donors]})\n"
        f"Runtime device:      {pkg.device}"
    )

    # 1. Factual Q&A Dark-Memory OFF vs ON toggle on held-out indexed entities
    toggle_demos: list[dict[str, Any]] = []
    print("\n--- 1. Live Dark-Memory OFF vs. ON Toggle (No Backbone Reload) ---")
    showcase_prompts: list[tuple[str, str | None]] = []
    eval_json = Path(package_dir) / "eval_results.json"
    if eval_json.exists():
        eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
        for row in eval_data.get("rows", []):
            if row.get("variant", "").startswith("primary_platos_key"):
                for ex in row.get("recovered_examples", [])[:4]:
                    showcase_prompts.append((ex["prompt"], None))
                break
    if not showcase_prompts:
        splits = split_facts_by_subject(load_facts(), seed=int(pkg.manifest.get("seed", 42)))
        for f in splits.held_out_indexed[:4]:
            showcase_prompts.append((f.direct_prompt(), f.subject))

    for prompt, subj in showcase_prompts:
        res = compare_off_vs_on_completion(pkg, prompt, subject_override=subj, max_new_tokens=10)
        toggle_demos.append(res)
        print(f"\nPrompt: {prompt}  [matched entity: {res['matched_entity']}]")
        print(f"  [OFF] {res['output_off']}")
        print(f"  [ON ] {res['output_on']}")

    # 2. General Q&A (chat mode)
    print("\n--- 2. General Q&A ---")
    qa_questions = [
        "Explain in two sentences why plants need sunlight.",
        "What is the difference between RAM and storage on a computer?",
    ]
    qa_results = []
    for q in qa_questions:
        ans, matched = run_chat_generation(pkg, format_qa_messages(q), max_new_tokens=80, enable_platos=True)
        qa_results.append({"question": q, "answer": ans, "matched_entity": matched})
        print(f"\nQ: {q}\nA: {ans}")

    # 3. Held-out Text Summarization (OFF vs ON non-regression)
    print("\n--- 3. Text Summarization (Held-Out Passages) ---")
    held_summaries = [s for s in load_summaries() if s.split == "held_out"][:2]
    summ_results = []
    for rec in held_summaries:
        pkg.platos_module.set_enabled(False)
        s_off = generate_summary(
            pkg.model, pkg.tokenizer, rec.passage, device=pkg.device, platos_module=pkg.platos_module
        )
        pkg.platos_module.set_enabled(True)
        s_on = generate_summary(
            pkg.model, pkg.tokenizer, rec.passage, device=pkg.device, platos_module=pkg.platos_module
        )
        summ_results.append({"doc_id": rec.doc_id, "summary_off": s_off, "summary_on": s_on})
        print(f"\n[{rec.domain.upper()}] Passage: {rec.passage}")
        print(f"  Summary [OFF]: {s_off}")
        print(f"  Summary [ON ]: {s_on}")

    # 4. Best-effort Text Editing
    print("\n--- 4. Text Editing (Best-Effort Demo) ---")
    raw_text = "The meeting was kind of long and we talked about lots of stuff and decided to launch next Friday."
    edit_ans, _ = run_chat_generation(
        pkg,
        format_edit_messages(raw_text, "Rewrite this in one crisp, professional sentence."),
        max_new_tokens=48,
        enable_platos=True,
    )
    print(f"Original: {raw_text}\nEdited:   {edit_ans}")

    return {
        "audit": audit.to_dict(),
        "toggle_demos": toggle_demos,
        "qa_results": qa_results,
        "summary_results": summ_results,
        "edit_result": edit_ans,
    }


def run_interactive_repl(package_dir: Path, device: str = "auto") -> None:
    """Launch an interactive CLI REPL with instant zero-reload `/toggle` and `/compare`."""
    pkg = load_platos_key_package(package_dir, device=device)
    print(
        f"Plato's Key <=130M ready ({pkg.audit.total_params:,} params, device={pkg.device}).\n"
        "Commands: /toggle | /compare <prompt> | /summarize <text> | /quit"
    )
    while True:
        state = "ON" if pkg.platos_module.enabled else "OFF"
        try:
            line = input(f"\n[Plato={state}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/toggle":
            pkg.platos_module.set_enabled(not pkg.platos_module.enabled)
            print(f"Plato's Key toggled {'ON' if pkg.platos_module.enabled else 'OFF'} (no reload).")
            continue
        if line.startswith("/compare "):
            prompt = line[len("/compare ") :].strip()
            res = compare_off_vs_on_completion(pkg, prompt, max_new_tokens=24)
            print(f"Matched entity: {res['matched_entity']}")
            print(f"  [OFF] {res['output_off']}")
            print(f"  [ON ] {res['output_on']}")
            continue
        if line.startswith("/summarize "):
            passage = line[len("/summarize ") :].strip()
            print(
                generate_summary(
                    pkg.model,
                    pkg.tokenizer,
                    passage,
                    device=pkg.device,
                    platos_module=pkg.platos_module,
                )
            )
            continue

        ans, matched = run_chat_generation(
            pkg,
            format_qa_messages(line),
            max_new_tokens=96,
            enable_platos=pkg.platos_module.enabled,
        )
        if matched:
            print(f"[Injected 256D Procrustes key for '{matched}']")
        print(ans)
