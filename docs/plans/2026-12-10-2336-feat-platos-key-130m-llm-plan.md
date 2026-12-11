---
title: Plato's Key 130M Zero-Backprop LLM Demo - Plan
type: feat
date: 2026-12-10
topic: platos-key-130m-llm
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# Plato's Key 130M Zero-Backprop LLM Demo - Plan

## Goal Capsule

- **Objective:** Demonstrate convincingly, on a local Apple M2 laptop with minimal disk footprint, that a self-contained small LLM assembled from multiple open-source models without training delivers coherent general Q&A and text summarization—with measurable causal transfer gains on Q&A and non-regressing summarization—relative to unaligned and single-backbone baselines.
- **Means:** Pair a compact instruct backbone (trimmed only as needed in closed form) with an embedded 256-dimensional Plato's Key module—holding closed-form Procrustes maps and a compact pre-indexed 256D donor entity key-bank (Approach C)—within 130M total parameters, delivered alongside a live ON/OFF toggle demo and a reproducible ablation suite that includes both the unmodified source backbone and a weight-grafted comparison variant (Approach A).
- **Product Authority:** This Product Contract governs the 130M model package, sequential offline assembly workflow, local interactive demo, and reproducible benchmark suite; native GGUF export, gradient-based training, and cloud deployment are out of scope.
- **Execution Profile:** Single PR on branch `feat/platos-key-130m-pipeline` against `SomSamantray/platos-key-130m` (`main`), implemented via `ce-work`, verified locally on Apple M2 MPS + pytest CI, pushed, opened as a PR, watched to green CI, and merged per user authorization.
- **Stop Conditions:** Stop and escalate if the assembled model exceeds 130,000,000 parameters, if any gradient descent step is required, if peak temporary donor cache exceeds 5 GB, or if any settled decision is invalidated.
- **Open Blockers:** None.

---

## Product Contract

### Summary

A self-contained, ≤ 130M parameter local LLM assembled strictly through closed-form math (Orthogonal Procrustes rotations, Frobenius global scaling, and activation-aware compression) from multiple open-source model families, paired with a live interactive demo and a reproducible ablation suite. The primary model pairs a compact instruct backbone (compressed only as needed to fit the budget) with an embedded 256-dimensional Plato's Key alignment module that can be toggled off and on live during general Q&A and text summarization, while the benchmark suite measures transfer against unmodified and compressed single backbones, unaligned controls, mis-scaled baselines, mKNN-selected layers, and a weight-grafted 130M comparison variant.

### Problem Frame

Stanford Hazy Research's *Plato's Key* post showed that a closed-form orthogonal rotation and global scalar let one frozen LLM use another's hidden states for factual recall and unlock stored "dark memories." Turning that research insight into a credible live demonstration faces two opposite traps. Running an off-the-shelf small LLM proves nothing about cross-family representation transfer, while naively bolting weights together from different model families without backpropagation causes vocabulary mismatches, compounding layer drift, and incoherent output—and downloading multiple large checkpoints quickly exhausts a 37 GB free disk on a 16 GB laptop.

### Key Decisions

- **130M parameter ceiling** (session-settled: user-directed — chosen over 90M: leaves enough room for Transformer layers and an alignment module after the vocabulary embedding table). Governs R1, R4.
- **Strict zero-backprop closed-form assembly anchored on one compact backbone** (session-settled: user-approved — chosen over local LoRA healing, pure multi-family Frankenstein stitching, and distillation: preserves the blog's zero-gradient premise while protecting generation fluency). Governs R3, R4.
- **Hybrid architecture with Approach C primary and Approach A in ablations** (session-settled: user-directed — chosen over pure weight-grafting, top-down 360M–500M shrinking, or Approach C alone: maximizes live demo fluency while directly testing weight-space grafting in the benchmark suite). Governs R4, R5, R10.
- **Strict zero-donor runtime via an embedded pre-indexed 256D donor entity key-bank** (session-settled: user-directed — chosen over relaxing R2 to run a donor encoder at inference time or splitting into a weight-grafted primary plus live-donor showcase: keeps the 130M package 100% self-contained while evaluating out-of-sample Procrustes generalization on indexed entities disjoint from the rotation fit set). Governs R1, R2, R4, R5, R9.
- **Live task demo paired with a reproducible ablation showcase** (session-settled: user-directed — chosen over standalone GGUF export or provenance UI alone: gives the audience both live Q&A/summarization proof and verifiable experimental controls). Governs R7, R8, R9, R10.
- **Lightweight local Python runtime over native GGUF export** — custom middle-layer alignment hooks run directly at inference time without fighting unmodified GGUF runtime constraints. Governs R2, R7, R8.
- **Sequential single-donor offline processing across 2–3 families** — downloading, calibrating, and deleting one compact donor at a time keeps temporary disk usage small on a 37 GB free disk while still establishing cross-family transfer. Governs R4, R6.
- **General Q&A and text summarization as the sole committed task bar** — calibration data and required coherence guarantees target Q&A and summarization exclusively, while the interactive demo still accepts free-form editing prompts on a best-effort basis. Governs R7, R9.

### Requirements

**Model Package and Parameter Budget**

- R1. Total parameter count of the assembled primary model—including embeddings, compressed backbone weights, and the embedded Plato's Key module—must not exceed 130M parameters.
- R2. The assembled 130M model package must execute self-contained at inference time with zero external donor weights present on disk.

**Zero-Backprop Assembly and Alignment**

- R3. All backbone compression and cross-model alignment steps must use strictly closed-form math (Orthogonal Procrustes rotations, Frobenius global scaling, and activation-aware SVD or pruning) fit on fewer than 5,000 calibration examples, with zero gradient descent or backpropagation.
- R4. The primary model must anchor on one compact instruct backbone and tokenizer, reserving a mechanism-sized parameter budget inside the R1 cap for an embedded 256-dimensional Plato's Key module—containing closed-form Procrustes maps and a compact pre-indexed 256D donor entity key-bank storing donor subject keys only, never answers—harvested offline from 2–3 distinct open-source model families (applying minimal or zero closed-form backbone trimming when the chosen backbone and module already fit).
- R5. When the embedded Plato's Key module is enabled during inference, it must look up the prompt's subject in the pre-indexed 256D donor key-bank when present and inject the Frobenius-scaled Orthogonal Procrustes rotated key at the causally validated 22–38% depth layers, leaving unindexed prompts untouched so non-indexed Q&A and summarization pass cleanly through the backbone.

**Local Resource Efficiency**

- R6. Offline assembly must execute locally on an Apple M2 with 16 GB unified memory by downloading, extracting compact alignment artifacts from, and deleting one compact donor model (≤ 1.5B parameters) at a time so peak temporary disk usage stays within 5 GB.

**Live Demo Experience**

- R7. The local Python demo runtime must accept interactive prompts for general Q&A and short-to-medium text summarization—returning coherent responses from the assembled 130M model—while allowing arbitrary free-form prompts (such as text editing) on a best-effort basis.
- R8. While running live inference in the demo, the presenter must be able to toggle the embedded Plato's Key module off and on for the same prompt without reloading the backbone.

**Reproducible Benchmark and Ablation Showcase**

- R9. The evaluation suite must measure held-out general Q&A accuracy, dark-memory recovery rate on pre-indexed entities strictly disjoint from the R3 Procrustes-fit calibration split (restricted to missed facts verified as latently stored in the backbone via non-circular probes such as few-shot examples, prompt paraphrases, or candidate ranking), and text summarization quality on passages strictly disjoint from calibration.
- R10. The evaluation suite must report side-by-side ablations comparing the primary Plato-Key Augmented 130M model against the unmodified source instruct backbone, the compressed single backbone alone (when trimmed), random or unaligned rotation controls, least-squares scaling, mKNN-selected layers, and a weight-grafted 130M variant (Approach A).

```mermaid
flowchart TB
  subgraph Offline["Offline Sequential Assembly (Zero Backprop, <= 5 GB Peak Temp Disk)"]
    B["Compact Instruct Backbone"] --> C["Backbone Fit / Minimal Closed-Form Trim"]
    D1["Donor Family 1 (<=1.5B)"] --> E1["Fit 256D Procrustes Map + Harvest Indexed 256D Subject Keys, Then Delete Donor"]
    D2["Donor Family 2-3 (<=1.5B)"] --> E2["Fit 256D Procrustes Map + Harvest Indexed 256D Subject Keys, Then Delete Donor"]
    C --> P["Self-Contained <=130M Package (Backbone + Maps + 256D Key-Bank; Zero Donors on Disk)"]
    E1 --> P
    E2 --> P
  end
  subgraph Runtime["Live Demo & Ablation Runtime"]
    P --> T{"Plato's Key Toggle (22-38% Depth)"}
    T -->|OFF| O1["Backbone-Only Output"]
    T -->|ON| O2["Procrustes-Rotated Key Injection (Indexed Q&A) & Non-Regressing Summarization"]
  end
```

### Actors

- A1. **Demo Presenter / Developer** — runs the sequential offline assembly pipeline on an Apple M2 laptop, executes the reproducible ablation suite, and operates the live interactive demo.
- A2. **Demo Audience** — watches live general Q&A and summarization outputs alongside the OFF/ON toggle and benchmark tables to judge whether cross-model zero-backprop alignment worked.

### Key Flows

- F1. Sequential Offline Model Assembly
  - **Trigger:** A1 starts the offline build pipeline on the local M2 machine.
  - **Actors:** A1
  - **Steps:** Prepare the compact instruct backbone (applying only the minimum closed-form compression needed to reserve the mechanism-sized alignment budget inside 130M); iterate sequentially over 2–3 compact donor models, downloading one donor at a time, collecting paired calibration activations, fitting closed-form 256D Frobenius-scaled Procrustes maps and alignment artifacts, and deleting the donor checkpoint before loading the next; package the final ≤ 130M artifact and build the Approach A weight-grafted 130M comparison artifact.
  - **Outcome:** A self-contained ≤ 130M model package is written to disk with zero donor checkpoints left behind.
  - **Covered by:** R1, R2, R3, R4, R6

- F2. Live Interactive Demo with Alignment Toggle
  - **Trigger:** A1 launches the local Python demo for A2 and submits a general Q&A or text summarization prompt (or free-form prompt).
  - **Actors:** A1, A2
  - **Steps:** Load the self-contained 130M package once into memory; run the prompt with the Plato's Key module toggled OFF to show baseline backbone behavior; toggle the module ON for the same prompt without reloading the backbone and display the updated response side by side.
  - **Outcome:** A2 observes coherent responses, live Q&A improvement (such as unlocked dark-memory facts), and non-regressing summarization quality from the same 130M model.
  - **Covered by:** R2, R5, R7, R8

- F3. Reproducible Ablation Benchmark Run
  - **Trigger:** A1 executes the evaluation script on held-out Q&A and summarization benchmarks.
  - **Actors:** A1, A2
  - **Steps:** Verify subject/passage disjointness from the calibration split and run non-circular latent-knowledge checks on dark-memory probes; evaluate the primary 130M model alongside the unmodified source instruct backbone, the compressed single backbone (when trimmed), random/unaligned controls, least-squares scale, mKNN-selected layers, and the Approach A weight-grafted 130M variant; print a structured summary table of scores, deltas against both single-backbone baselines, and parameter counts.
  - **Outcome:** Reproducible quantitative evidence verifying parameter budget compliance and demonstrating how Frobenius-scaled 22–38% depth Procrustes alignment compares against controls, single backbones, and weight-space grafting.
  - **Covered by:** R1, R3, R9, R10

### Acceptance Examples

- AE1. Parameter cap and zero-donor runtime isolation
  - **Covers R1, R2.**
  - **Given:** The offline assembly pipeline has completed and all donor cache directories have been cleared.
  - **When:** The parameter-audit check inspects the saved model package and the demo runtime loads it offline.
  - **Then:** Reported total parameter count (embeddings + backbone + alignment module) is ≤ 130,000,000, and inference succeeds with no network access and no donor model files on disk.

- AE2. Live OFF/ON toggle proves out-of-sample dark-memory recovery without reload
  - **Covers R5, R7, R8, R9.**
  - **Given:** The demo runtime is loaded with a Q&A prompt about a pre-indexed entity that was excluded from the R3 Procrustes-fit calibration split, where the backbone misses on direct prompting despite passing a non-circular latent-knowledge probe (few-shot, paraphrase, or candidate ranking).
  - **When:** A1 runs the prompt with the Plato's Key module toggled OFF and then immediately runs the same prompt with the module toggled ON.
  - **Then:** The backbone does not reload between runs, and the ON run retrieves the entity's pre-indexed 256D donor key, applies the out-of-sample Frobenius-scaled Procrustes map at 22–38% depth, and flips the response to the correct answer.

- AE3. Sequential disk discipline during build
  - **Covers R6.**
  - **Given:** The build starts on an Apple M2 with ≤ 37 GB free disk and 3 donor families configured.
  - **When:** The offline pipeline finishes processing Donor 1 and begins Donor 2.
  - **Then:** Donor 1's raw weights are already removed from disk before Donor 2 downloads, keeping peak temporary storage at or below 5 GB.

- AE4. Honest ablation separation on held-out benchmarks
  - **Covers R3, R9, R10.**
  - **Given:** Held-out factual Q&A and summarization test sets with zero subject or passage overlap against the calibration set.
  - **When:** The benchmark suite executes all configured ablation variants.
  - **Then:** The output table includes exact scores for the primary model, unmodified source backbone, compressed single backbone (when trimmed), random/unaligned control, least-squares scaling, mKNN-selected layer, and Approach A weight-grafted 130M variant—confirming OFF-vs-ON non-regression on summarization and zero gradient steps executed anywhere in the pipeline.

### Success Criteria

- **Coherent live performance:** On a curated held-out demo set of general Q&A and short-to-medium text summarization prompts, the assembled ≤ 130M model produces fluent, non-repetitive, factually grounded responses suitable for a live audience without cherry-picking memorized calibration items.
- **Clear causal transfer lift and summarization non-regression:** On held-out dark-memory Q&A probes (when latent dark-memory density is non-trivial under R9's non-circular probes), the Plato's Key module recovers a statistically significant share of missed facts while random/unaligned controls remain near zero; on text summarization, toggling the module ON matches or exceeds backbone-only fluency and summary quality, and net deltas against the unmodified source backbone are reported transparently.
- **Frobenius and depth validation:** The ablation table reproduces the key structural claims from *Plato's Key*—causally selected 22–38% depth outperforms mKNN-selected early layers, and Frobenius global scaling matches or beats least-squares scaling.
- **Reproducible end-to-end build:** A fresh run of the build and benchmark scripts on the local Apple M2 machine completes cleanly within the R6 memory and disk budget.

### Scope Boundaries

**Deferred for later**

- Exporting the aligned model into a custom `llama.cpp` / GGUF operator or WebGPU browser build.
- Running a live compact donor encoder alongside the 130M recipient to support Plato's Key transfer on arbitrary unindexed subjects outside the pre-indexed key-bank.
- Scaling donor alignment beyond 3 families toward a full 12-model generalized Procrustes hub space.
- Evaluating a separate lightweight local healing pass (e.g., LoRA) after the zero-backprop baseline is proven.

**Outside this product's identity**

- Any gradient descent, backpropagation, fine-tuning, DPO, or knowledge distillation during model construction.
- Long-context (multi-page / 32K+ token) document summarization, complex multi-hop coding/math reasoning, or multimodal inputs.
- Production cloud hosting, multi-tenant API serving, or polished SaaS UI beyond a clean local demo interface.

### Dependencies and Assumptions

- **Verified local hardware:** Apple M2 with 16 GB unified memory and 37 GB available disk space at brainstorm time.
- **Open-source model access:** Compact open-source instruct checkpoints (≤ 1.5B parameters) across 2–3 distinct families are publicly downloadable from Hugging Face without gated-access blockers during offline assembly.
- **Transfer generalization and small-scale dark-memory assumption:** Extending *Plato's Key*'s single-hop factual recall alignment into summarization steering—and finding dense latent dark memories inside a ≤ 130M backbone (over 12× smaller than the Stanford post's smallest 1.5B model)—are both unverified until measured; if summarization remains driven primarily by the backbone or if latent dark-memory density at ≤ 130M is sparse under R9's non-circular probes, the ablation table reports that empirical outcome transparently rather than cherry-picking or hiding it.

### Outstanding Questions

**Resolve Before Planning**

None.

**Deferred to Planning**

- Exact compact instruct backbone checkpoint and the 2–3 cross-family donor checkpoints (≤ 1.5B each) that best fit the embedding-budget and disk constraints.
- Exact closed-form backbone compression technique (width/SVD pruning vs. layer fusion + closed-form compensation, or zero trimming if a ≤ 125M backbone already fits), key-bank entity capacity (e.g., 2,000–10,000 entities × 256D), and entity-matching / span-injection mechanism inside 130M.
- Exact calibration dataset composition (< 5,000 samples covering factual Q&A and text summarization) and held-out evaluation benchmarks/metrics (e.g., ROUGE/rubric for summarization, exact-match/ranking for Q&A and dark memories).
- Exact closed-form weight-grafting recipe for the Approach A comparison row and how multi-donor 256D keys combine behind the single OFF/ON toggle.
- Minimal demo presentation format (CLI side-by-side vs. tiny local web UI).

### Sources and Research

- **Plato's Key (Stanford Hazy Research, Nov 25, 2026):** `https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key` — establishes closed-form Orthogonal Procrustes rotation + Frobenius norm scaling, 22–38% depth functional peak vs. 5% mKNN peak, 256D PCA retention (74%), chaining transitivity (99%), and 18% dark-memory recovery across 12 LLMs.
- **Training-free compression literature (2025–2026):** ProcrustesGPT (orthogonal rotation into compressible bases), SVD-Surgeon (closed-form second-order singular-value compensation), Layer Fusion (weight-space layer merging), and Prune&Comp (training-free magnitude compensation).
- **Compact small-LLM baselines:** `SmolLM2-135M-Instruct` (49K vocab, 2T tokens) and `MobileLLM-125M` (deep-and-thin GQA + tied embeddings) establish realistic fluency expectations and vocabulary-budget constraints near 130M parameters.
- **Local environment baseline:** Verified on host (`Apple M2`, 16 GB unified RAM, 37 GB free disk on `/`).


---

## Planning Contract

### Key Technical Decisions

- KTD1. **Anchor backbone and minimal Block-Influence layer trimming** — Use `HuggingFaceTB/SmolLM2-135M-Instruct` (134.52M params, 30 layers, $d=576$, 49K tied vocab, ~270 MB BF16, ungated) as the compact instruct backbone, trimming the 2 least-influential late-middle layers outside the 22–38% transfer zone via closed-form ShortGPT Block-Influence scoring to land at ~127.43M backbone parameters (~2.57M headroom strictly under R1's 130M ceiling). Preserves 93.3% of native layers to protect summarization and general Q&A fluency without gradient healing. Governs R1, R3, R4.
- KTD2. **Ungated compact cross-family donor set with sequential isolated cache cleanup** — Use `Qwen/Qwen2.5-0.5B-Instruct` (Qwen2 family, 494M, ~1.0 GB) and `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (Llama family, 1.1B, ~2.2 GB) as the default cross-family donors (with optional 3rd donor `HuggingFaceTB/SmolLM2-360M-Instruct` at ~724 MB for within-vs-cross-family checks or `ibm-granite/granite-3.1-1b-a400m-instruct` on Colab L4/T4), downloading one donor at a time into a dedicated temporary `.hf_cache/` directory and purging it before starting the next so peak temporary disk stays ≤ 2.8 GB (well inside R6's 5 GB budget). Governs R4, R6.
- KTD3. **256D canonical PCA + Frobenius-scaled Orthogonal Procrustes key-bank architecture** — Project donor and recipient subject-key activations into top-$r$ ($r \le 256$) principal components, solve the closed-form thin-SVD Orthogonal Procrustes rotation $R = U V^\top$ with Frobenius global scale $s = \|\tilde{Z}_B\|_F / \|\tilde{Z}_A\|_F$ on calibration subjects only, and store only the compressed FP16 256D donor subject keys (never answers) for strictly disjoint held-out indexed entities inside the ≤ 130M package (e.g., 1,000–4,000 entities ≈ 0.26M–1.02M params). At runtime, a forward hook at the causally validated layer inside 22–38% depth locates an indexed entity span in the prompt, rotates its 256D donor key on the fly via $sR$ into recipient space, and injects it at the last subject token; unindexed prompts pass through untouched. Governs R1, R2, R3, R4, R5, R8, R9.
- KTD4. **Multi-donor fusion via confidence-weighted 256D aligned key averaging** — When multiple donor families hold a key for the same indexed entity, project each donor's 256D key into the recipient's 256D PCA frame via its own $s_k R_k$ map and average (weighted by validation transfer accuracy) with global Frobenius norm preservation, exposing both per-donor and fused diagnostics in the benchmark suite so destructive interference is caught transparently. Governs R4, R5, R10.
- KTD5. **Approach A closed-form weight-grafted 130M comparison variant** — Construct the R10 Approach A ablation row on the same trimmed ~127.43M backbone by mapping a donor layer's top-$r$ MLP down-projection subspace into the recipient's residual basis via the calibration Procrustes rotation $R$ and blending a closed-form scaled low-rank delta into the recipient's middle-layer MLP weights with zero extra inference parameters. Governs R3, R10.
- KTD6. **Non-circular dark-memory probing and subject-disjoint evaluation** — Build a clean, deterministic, zero-bloat JSON factual corpus (≥ 600 facts across 12+ relations with paraphrase templates and distractors) plus a disjoint short-to-medium summarization benchmark, strictly partitioned by subject so no indexed test entity ever appears in the Procrustes calibration split. Classify a recipient miss as a dark memory only if the backbone passes at least one non-circular check (3-shot in-context examples, paraphrased prompt, or top-1 log-probability ranking among same-relation answers). Governs R9, R10.
- KTD7. **Local Apple M2 MPS execution + one-click Google Colab L4/T4 deep-inference notebook** — Run the full offline build, unit tests, parameter audit, and ablation suite locally on Apple M2 MPS (with CPU fallback in CI), and ship a reproducible `notebooks/platos_key_130m_colab.ipynb` configured for Google Colab L4/T4 GPUs for deeper multi-donor inference and larger entity-bank testing. Governs R6, R7, R10.

### High-Level Technical Design

```text
src/platos_key/
├── config.py          # Model specs, budget caps (130M params, 5GB temp disk), layer ranges
├── param_audit.py     # Exact parameter counting (backbone + embeddings + module + key-bank) & disk monitor
├── data.py            # Curated factual corpus (12+ relations), strict subject-disjoint splits, summarization set
├── math_core.py       # Closed-form PCA, Orthogonal Procrustes (Frobenius vs LS vs random/shuffled), mKNN
├── compression.py     # ShortGPT Block-Influence scoring + closed-form layer trimming
├── weight_graft.py    # Approach A closed-form Procrustes-aligned MLP subspace weight grafting
├── module.py          # PlatosKeyModule (256D maps + pre-indexed key-bank + 22-38% depth hook + OFF/ON toggle)
├── packaging.py       # Self-contained save/load with zero external donors & parameter-cap assertion
├── build.py           # Sequential 1-donor-at-a-time M2/MPS/CUDA assembly orchestrator + cache purge
├── evaluate.py        # Reproducible R10 ablation runner (all 7 variants) + non-circular dark-memory probes + ROUGE-L
└── demo.py            # Interactive CLI & side-by-side live OFF/ON toggle showcase
```

### Risks and Mitigations

- **Low dark-memory density at ~127M scale:** `SmolLM2-135M-Instruct` is ~12× smaller than the Stanford post's smallest 1.5B model. Mitigation: include a broad, well-known factual relation pool (capitals, countries, elements, authors, planets, landmarks, directors, currencies) so the backbone actually stores hundreds of facts, apply R9's three non-circular probes, and report exact counts transparently even when density is lower than at 8B scale.
- **Tokenizer span alignment across families:** Different tokenizers split multi-word entities differently. Mitigation: align activations on the **last token of the subject span** in each model's own tokenizer using deterministic character-offset / prefix-length matching (`len(tokenize(prefix_with_subject)) - 1`), mirroring Plato's Key exactly.
- **Layer pruning fluency sensitivity:** Removing 2 layers from a 30-layer 135M model without fine-tuning can slightly shift residual norms. Mitigation: protect layers `[0..4]`, the causal transfer band `[6..12]`, and final layers `[25..29]`, prune only the 2 lowest-BI late-middle layers, and verify perplexity / summarization ROUGE-L directly against the unmodified 134.5M source backbone in R10.

---

## Implementation Units

### U1. Project Scaffolding, Parameter Audit, and Temp-Cache Guard
- **Goal:** Create the `uv`-managed Python 3.12 package structure, central config, exact parameter auditor, and sequential temporary-disk guard.
- **Requirements:** R1, R2, R6
- **Files:** `pyproject.toml`, `src/platos_key/__init__.py`, `src/platos_key/config.py`, `src/platos_key/param_audit.py`
- **Approach:** Define immutable budget constants (`MAX_TOTAL_PARAMS = 130_000_000`, `MAX_TEMP_DISK_BYTES = 5 * 1024**3`, `SUBSPACE_DIM = 256`), implement exact parameter auditing across `nn.Module` weights (respecting tied embeddings cleanly without double-counting, while counting all Plato's Key projection matrices and FP16 key-bank tensors explicitly), and implement `TemporaryDonorCache` context manager that downloads into an isolated repo-local `.hf_cache/<donor>` dir, records peak byte size, and wipes it on exit.
- **Test Scenarios:** Parameter audit counts tied vs. untied embeddings accurately, fails loudly when total params exceed 130,000,000, and `TemporaryDonorCache` guarantees directory deletion even on exceptions.
- **Verification:** `uv run pytest tests/test_packaging_and_toggle.py -k "param_audit or temp_cache"`

### U2. Curated Subject-Disjoint Factual Q&A, Dark-Memory, and Summarization Corpus
- **Goal:** Provide a self-contained, deterministic dataset of structured factual triples (with paraphrase & 3-shot templates) and short-to-medium text summarization passages with strict subject-disjoint splits.
- **Requirements:** R3, R7, R9
- **Files:** `src/platos_key/data.py`, `data/facts.json`, `data/summaries.json`
- **Approach:** Author ≥ 500 high-signal factual triples across 10+ relations (capitals, country-continents, authors, film directors, chemical symbols, currencies, inventions, landmarks, planets, languages) plus ≥ 20 realistic short-to-medium summarization passages with reference summaries and 5 best-effort editing demo prompts. Partition facts deterministically by **subject** into `calibration` (used solely to fit PCA + Procrustes $R, s$; strictly < 5,000 examples), `validation` (for causal layer-pair selection), and `held_out_indexed` (strictly disjoint subjects whose 256D donor keys are indexed into the runtime bank for out-of-sample transfer & dark-memory evaluation). Expose `assert_disjoint_splits()` enforced by both `build.py` and `evaluate.py`.
- **Test Scenarios:** Zero subject overlap across calibration/validation/held_out splits; zero passage overlap; prompt formatting produces valid subject-end token positions; total calibration size strictly < 5,000.
- **Verification:** `uv run pytest tests/test_data_disjointness.py`

### U3. Closed-Form Math Core, Backbone Compression, and Approach A Weight Grafting
- **Goal:** Implement every closed-form linear-algebra primitive (256D PCA, Frobenius-scaled Orthogonal Procrustes, ablation controls, mKNN, Block-Influence layer trimming, and Approach A weight grafting) with zero backpropagation.
- **Requirements:** R3, R4, R5, R10
- **Files:** `src/platos_key/math_core.py`, `src/platos_key/compression.py`, `src/platos_key/weight_graft.py`
- **Approach:** Follow KTD1, KTD3, and KTD5. Implement `fit_pca`, `fit_procrustes` (with `scale_mode` in `{"frobenius", "least_squares"}` plus `"random_orthogonal"` and `"shuffled"` controls), `compute_mknn` (exact mutual $k$-NN overlap), `compute_block_influence` + `prune_layers_closed_form` (removing the 2 lowest-BI non-protected layers and updating `config.num_hidden_layers`), and `graft_donor_mlp_subspace` (Approach A closed-form Procrustes-rotated low-rank MLP weight delta). Use `torch.no_grad()` everywhere; zero `.backward()` or optimizer code in the repository.
- **Test Scenarios:** Procrustes recovers exact synthetic rotation + Frobenius scale ($10^{-5}$ tolerance); Frobenius scale preserves target Frobenius norm while LS scale shrinks on noisy pairs; mKNN reaches 1.0 on identical geometries and drops on shuffled data; pruning reduces layer count and params strictly below 130M; Approach A grafting preserves parameter count and produces finite logits.
- **Verification:** `uv run pytest tests/test_math_core.py tests/test_compression_and_graft.py`

### U4. Embedded Plato's Key Module and Self-Contained ≤ 130M Packaging
- **Goal:** Build the runtime `PlatosKeyModule`, 22–38% depth forward hook with instant zero-reload OFF/ON toggle, and self-contained offline save/load format.
- **Requirements:** R1, R2, R4, R5, R8
- **Files:** `src/platos_key/module.py`, `src/platos_key/packaging.py`
- **Approach:** Implement `PlatosKeyModule` storing recipient PCA basis (`U_B`, `mu_B`), per-donor orthogonal Procrustes maps (`R_k`, `s_k`, `mu_A_k`), donor weights, and the FP16 pre-indexed 256D entity key-bank (keys only—verified no answer strings stored in the artifact). Register a PyTorch forward hook at the causally selected layer $\ell_B$ that intercepts the residual stream at the matched subject's last token position when `enabled=True`, blends/injects the Procrustes-rotated donor key (supporting `alpha` blend factor and `mode` switching for ablations), and leaves unindexed prompts and `enabled=False` passes completely untouched. `save_package` / `load_package` verify `total_params <= 130_000_000` and work with `local_files_only=True` and zero donor files on disk.
- **Test Scenarios:** OFF/ON toggle flips hidden state at the exact target layer and subject token without reloading backbone weights; unindexed prompts produce bit-identical logits OFF vs. ON; saved package reloads offline with exact parameter audit ≤ 130M and passes zero-answer-leakage check.
- **Verification:** `uv run pytest tests/test_packaging_and_toggle.py`

### U5. Sequential Zero-Backprop Offline Assembly Pipeline
- **Goal:** Orchestrate end-to-end sequential model assembly on Apple M2 MPS/CPU (or Colab CUDA) within the 5 GB temporary disk cap.
- **Requirements:** R1, R2, R3, R4, R5, R6
- **Files:** `src/platos_key/build.py`, `scripts/run_build.py`
- **Approach:** Load `SmolLM2-135M-Instruct` (~270 MB), score Block Influence on calibration passages, trim 2 layers to ~127.43M, record unmodified and compressed backbone baselines, then loop sequentially over configured donors (`Qwen/Qwen2.5-0.5B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`) inside `TemporaryDonorCache`: extract last-subject-token activations across candidate layers, compute both causal transfer accuracy (on validation split) and mKNN similarity across layers, fit the 256D Frobenius-scaled Procrustes map (plus LS/random/mKNN ablation maps), harvest 256D donor subject keys for the disjoint held-out indexed entities, build the Approach A weight-grafted comparison checkpoint, purge the donor cache, and save the self-contained ≤ 130M package + `build_manifest.json` (parameter breakdown, peak temp disk bytes, causal vs. mKNN layer indices).
- **Test Scenarios:** End-to-end build runs with mock tiny HuggingFace-compatible Llama models in unit tests AND runs live on Apple M2 MPS with real checkpoints, verifying peak temp disk ≤ 5 GB and final package ≤ 130M params with zero donor files remaining.
- **Verification:** `uv run python scripts/run_build.py --output-dir artifacts/platos-key-130m`

### U6. Reproducible Ablation Suite and Live Interactive Demo
- **Goal:** Deliver the reproducible 7-variant ablation benchmark runner and the live interactive OFF/ON toggle demo for general Q&A, dark-memory unlocking, and text summarization.
- **Requirements:** R7, R8, R9, R10
- **Files:** `src/platos_key/evaluate.py`, `src/platos_key/demo.py`, `scripts/run_eval.py`, `scripts/run_demo.py`
- **Approach:** `evaluate.py` verifies split disjointness, runs non-circular dark-memory probes (3-shot ICL, paraphrase, candidate ranking) on the backbone to isolate genuine dark memories, evaluates all R10 variants (Primary Plato-Key Augmented ≤130M, Unmodified source backbone, Compressed single backbone, Random/unaligned control, Least-squares scale, mKNN-selected layer, and Approach A weight-grafted 130M) on held-out Q&A accuracy, dark-memory recovery, and summarization ROUGE-L + repetition rate, writing `eval_results.json` and `eval_report.md`. `demo.py` loads the ≤ 130M package once and supports both an interactive REPL (`/toggle`, `/compare`, `/summarize`, `/qa`, `/showcase`) and a scripted side-by-side live demo mode showing OFF vs. ON responses without reloading.
- **Test Scenarios:** Ablation script enforces disjointness, emits all 7 required rows with exact parameter counts and summarization non-regression delta, and demo toggles OFF/ON cleanly without reload.
- **Verification:** `uv run python scripts/run_eval.py --package-dir artifacts/platos-key-130m` and `uv run python scripts/run_demo.py --package-dir artifacts/platos-key-130m --showcase`

### U7. Tests, GitHub Actions CI, Documentation, and Colab L4/T4 Notebook
- **Goal:** Provide fast CI-safe unit/integration tests, GitHub Actions workflow, clear README with real measured M2 results, and a one-click Google Colab L4/T4 notebook for deep GPU inference and scaling tests.
- **Requirements:** R1–R10
- **Files:** `tests/test_math_core.py`, `tests/test_data_disjointness.py`, `tests/test_compression_and_graft.py`, `tests/test_packaging_and_toggle.py`, `.github/workflows/ci.yml`, `notebooks/platos_key_130m_colab.ipynb`, `README.md`
- **Approach:** Build deterministic synthetic-model tests covering all closed-form math, parameter audit, zero-backprop AST check (asserting zero `.backward()` / `torch.optim` usage in `src/`), sequential disk deletion, OFF/ON toggle, and ablation table generation so GitHub Actions CI passes fast without downloading multi-GB weights. Author `notebooks/platos_key_130m_colab.ipynb` targeting Colab L4/T4 GPUs (auto-detecting CUDA + `bfloat16`/`float16`) to run the full multi-donor build, deep inference benchmarks, and interactive showcase. Document verified Apple M2 results and exact reproduction commands in `README.md`.
- **Test Scenarios:** Full `pytest` passes in < 30s on CPU in CI; notebook JSON is valid `nbformat 4` with clean Colab GPU setup cells.
- **Verification:** `uv run pytest -v` and GitHub Actions CI green on PR.

---

## Verification Contract

| Gate | Command | Pass Criterion |
| :--- | :--- | :--- |
| Unit & integration tests | `uv run pytest -v` | 100% tests pass, including zero-backprop AST invariant, subject disjointness, parameter audit ≤ 130M, OFF/ON no-reload toggle, and sequential temp-cache cleanup |
| Live local M2 assembly | `uv run python scripts/run_build.py --output-dir artifacts/platos-key-130m` | Completes on Apple M2 MPS/CPU with `total_params <= 130_000_000`, `peak_temp_disk_bytes <= 5 GiB`, and zero donor checkpoints left on disk |
| Live local ablation suite | `uv run python scripts/run_eval.py --package-dir artifacts/platos-key-130m` | Emits all 7 R10 ablation rows with exact Q&A, dark-memory recovery, and summarization ROUGE-L / non-regression metrics on held-out disjoint splits |
| Live demo showcase | `uv run python scripts/run_demo.py --package-dir artifacts/platos-key-130m --showcase` | Loads package once offline, runs coherent Q&A & summarization prompts, and demonstrates OFF vs. ON toggle without reload |
| CI check | GitHub Actions `.github/workflows/ci.yml` | All checks green on the PR before merge |

---

## Definition of Done

- All Implementation Units (`U1`–`U7`) implemented cleanly in `src/platos_key/`, `scripts/`, `data/`, `tests/`, `notebooks/`, and `README.md`.
- Zero gradient descent, backpropagation, or optimizer calls anywhere in `src/` or `scripts/`.
- Real local Apple M2 run executed end-to-end: ≤ 130M model built from ≥ 2 distinct open-source model families (`SmolLM2-135M-Instruct` anchor + `Qwen2.5-0.5B-Instruct` + `TinyLlama-1.1B-Chat-v1.0` donors), audited under 130M params and 5 GB temp disk, evaluated across all 7 R10 ablation variants, and demonstrated live with coherent Q&A and summarization outputs recorded in `README.md`.
- Google Colab L4/T4 notebook verified structurally valid and linked from `README.md`.
- No dead-end or experimental scratch code left in the git diff; large binary model artifacts stay gitignored (`artifacts/`, `.hf_cache/`).
- PR opened against `SomSamantray/platos-key-130m`, CI green, and merged into `main` per user authorization.
