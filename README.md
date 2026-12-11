# Plato's Key 130M — Zero-Backprop Multi-Model LLM Demo

[![Open In Colab (L4/T4)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SomSamantray/platos-key-130m/blob/main/notebooks/platos_key_130m_colab.ipynb)

A self-contained, **≤ 130M parameter** local LLM assembled strictly with **closed-form linear algebra** (**zero gradient descent, zero backpropagation, zero fine-tuning**) from multiple open-source model families, inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

## What This Demonstrates

- **Strict ≤ 130M Parameter Budget (`129,045,376` total):** Audited across embeddings (`28.31M`), Wanda FFN-trimmed 30-layer Transformer backbone (`100.40M`), 256D Orthogonal Procrustes alignment maps (`0.28M`), and a compact FP16 pre-indexed 256D donor subject key-bank (`0.056M` — stores compressed donor subject keys only, never answers).
- **100% Zero Backpropagation:** Verified by an AST unit test asserting zero `.backward()`, `.step()`, `.zero_grad()`, or `torch.optim` usage anywhere in `src/` or `scripts/`.
- **Sequential Low-Disk Assembly (`2.05 GiB` peak temp disk):** Downloads, calibrates, and deletes one compact open-source donor (`≤ 1.5B`) at a time (`Qwen/Qwen2.5-0.5B-Instruct` → purged → `TinyLlama/TinyLlama-1.1B-Chat-v1.0` → purged), leaving **zero donor model weights on disk** at inference time.
- **Live Zero-Reload OFF/ON Toggle & Reproducible R10 Ablations:** Toggles the embedded 256D Plato's Key module off and on instantaneously at the causally validated middle layer (layer 8/30 = 26.7% depth) during live Q&A and text summarization.

---

## Verified Apple M2 MPS Results

Built and evaluated locally on an **Apple M2 (16 GB unified memory, MPS)** with strict subject-disjoint splits (`302` calibration facts, `70` validation facts, `124` held-out indexed facts across `110` unique held-out entities; `6` calibration vs. `12` held-out summarization passages).

| Variant | Total Params | Held-Out Q&A Acc | Dark-Mem Recov | Swap Transfer Acc | Summary ROUGE-L | Non-Repetition |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unmodified_source_backbone` (`SmolLM2-135M-Instruct`) | 134,515,008 | 64.5% (80/124) | 0/31 (0.0%) | 0.0% | 0.180 | 0.998 |
| `compressed_single_backbone (OFF)` (Wanda FFN, 30/30 layers) | 128,708,928 | 54.0% (67/124) | 0/36 (0.0%) | 0.8% | **0.230** | **1.000** |
| **`primary_platos_key_130m (Frobenius, 22-38%)`** | **129,045,376** | 39.5% (49/124) | 5/36 (13.9%) | **30.2%** | **0.230** | **1.000** |
| `single_donor_qwen25_05b (Frobenius)` | 129,045,376 | 37.1% (46/124) | 4/36 (11.1%) | 26.1% | 0.230 | 1.000 |
| `single_donor_tinyllama_11b (Frobenius)` | 129,045,376 | 27.4% (34/124) | 3/36 (8.3%) | 17.6% | 0.230 | 1.000 |
| `ablation_least_squares_scale` | 129,045,376 | 37.9% (47/124) | 6/36 (16.7%) | 30.2% | 0.230 | 1.000 |
| `ablation_mknn_selected_layer` | 129,045,376 | 38.7% (48/124) | 7/36 (19.4%) | 30.2% | 0.230 | 1.000 |
| `control_random_orthogonal` | 129,045,376 | 12.9% (16/124) | 3/36 (8.3%) | 3.4% | 0.230 | 1.000 |
| `control_shuffled_rotation` | 129,045,376 | 10.5% (13/124) | 2/36 (5.6%) | 4.2% | 0.230 | 1.000 |
| `approach_a_weight_grafted_130m` | 128,708,928 | 53.2% (66/124) | 1/36 (2.8%) | 0.0% | 0.223 | 1.000 |

### Key Takeaways from the Ablations

1. **Multi-donor fusion beats every single donor on causal transfer (`30.2%`):** Fusing `Qwen2.5-0.5B` (`26.1%`) and `TinyLlama-1.1B` (`17.6%`) in the 256D canonical space reaches **`30.2%`** causal swap transfer and **`39.5%`** direct Q&A—nearly **9×** higher swap transfer than random orthogonal controls (`3.4%`) and **7×** higher than shuffled controls (`4.2%`).
2. **Closed-form Wanda FFN pruning preserves 100% of depth and sharpens summarization (`0.230` ROUGE-L):** Trimming `intermediate_size` uniformly (`1536 → 1424`, 0 layers deleted) stays strictly inside 130M while improving held-out summarization ROUGE-L over the unmodified 134.5M backbone (`0.180 → 0.230`) with `1.000` non-repetition and exact OFF-vs-ON non-regression (vs. Approach A weight grafting at `0.223`).
3. **Live dark-memory unlocking (zero donor weights on disk):** Sample held-out entities excluded from the Procrustes calibration split:
   - `"The film Jurassic Park was directed by"` → **OFF:** `Ridley Scott...` | **ON:** `Steven Spielberg...`
   - `"The company Google is headquartered in"` → **OFF:** `, is a multinational...` | **ON:** `Mountain View, California...`
   - `"The famous landmark Sydney Opera House is located in"` → **OFF:** `the heart of the city...` | **ON:** `the city of Sydney, Australia.`
4. **Honest small-scale trade-offs reported transparently:** At 129M scale (~12× smaller than the Stanford post's smallest 1.5B model), unconditionally replacing native keys on direct prompts trades native Q&A accuracy (`54.0% → 39.5%`) in exchange for rescuing verified dark memories (`13.9%` Frobenius, `16.7%` LS, `19.4%` mKNN-layer vs. `5.6–8.3%` random/shuffled controls). On our 30-layer 129M model over the candidate layer grid, mKNN peaked at recipient layer 8 (matching causal selection) and donor layer 5, scoring competitively with causal selection.

---

## Quickstart (Local M2 / CPU / CUDA)

```bash
# 1. Install dependencies with uv (Python 3.12)
uv venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run fast unit & integration tests (includes zero-backprop AST invariant)
uv run pytest -v

# 3. Assemble the <=130M model sequentially (downloads & deletes donors one at a time; ~2.1 GiB peak temp disk)
uv run python scripts/run_build.py --output-dir artifacts/platos-key-130m --device auto

# 4. Run the full reproducible R10 ablation suite (100% offline, zero donor weights required)
uv run python scripts/run_eval.py --package-dir artifacts/platos-key-130m --device auto

# 5. Run the scripted OFF/ON showcase or launch the interactive REPL
uv run python scripts/run_demo.py --package-dir artifacts/platos-key-130m --showcase
uv run python scripts/run_demo.py --package-dir artifacts/platos-key-130m
```

## Deep GPU Testing on Google Colab (L4 / T4)

Open [`notebooks/platos_key_130m_colab.ipynb`](notebooks/platos_key_130m_colab.ipynb) directly in Google Colab on an **L4 or T4 GPU** to run the 3-donor build (`Qwen2.5-0.5B` + `TinyLlama-1.1B` + `SmolLM2-360M`), full R10 ablations, and deep inference showcase.

## Project Structure

- `src/platos_key/config.py` — Immutable parameter (`130M`) and temp-disk (`5 GiB`) budgets and donor specs.
- `src/platos_key/param_audit.py` — Exact unique-parameter auditor (respecting tied embeddings) and `TemporaryDonorCache`.
- `src/platos_key/data.py` & `data/` — 496 curated factual triples (441 unique subjects, 12 relations) with strict subject-disjoint splits + 18 disjoint summarization passages.
- `src/platos_key/math_core.py` — Closed-form 256D PCA, Orthogonal Procrustes (Frobenius, LS, random, shuffled), and mKNN.
- `src/platos_key/compression.py` — Closed-form Wanda FFN channel pruning and ShortGPT Block-Influence layer trimming.
- `src/platos_key/weight_graft.py` — Approach A closed-form Procrustes-aligned MLP subspace weight grafting.
- `src/platos_key/module.py` & `packaging.py` — Embedded `PlatosKeyModule` forward hook, zero-reload OFF/ON toggle, and offline safetensors packaging.
- `src/platos_key/build.py`, `evaluate.py`, `demo.py` — End-to-end sequential build, R10 ablation runner, and interactive demo.
- `docs/plans/2026-12-10-2336-feat-platos-key-130m-llm-plan.md` — Unified Product + Implementation Plan.
