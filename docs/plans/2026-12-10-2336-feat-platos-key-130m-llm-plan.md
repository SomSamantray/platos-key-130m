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
