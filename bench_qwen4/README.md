---
license: apache-2.0
language:
  - id
  - en
pretty_name: Extreme Quant Reality Bench
task_categories:
  - text-generation
  - question-answering
  - text-classification
size_categories:
  - n<1K
tags:
  - quantization
  - flash-offload
  - moe
  - lookatmyquant
  - qwen4
  - nusaagent
  - indonesian
  - tool-calling
  - rag-verification
  - benchmark
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test-00000-of-00001.parquet
---

# Extreme Quant Reality Bench (`ridloabelian/extreme-quant-reality-bench`)

An independent, reproducible, zero-leakage empirical benchmark comparing **ultra-compressed 35B-class MoE flash-offload vs. all-in-VRAM quantization** ([LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) `Qwen4-35B-A3B` 3.5-10.6 GB split `stock`/`fast` and 11.4 GB all-in-VRAM) against a **true sub-3.5 GB in-RAM 4B Indonesian enterprise specialist** ([`ridloabelian/nusaagent-qwen3-4b-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf) `Q4_K_M`, 2.50 GB on disk).

All evaluations were executed on **NVIDIA L4 (23,034 MiB VRAM, 52 GiB host RAM, 12 vCPUs)** across **`N = 120` unseen items** (`480` total evaluation rows in `data/test-00000-of-00001.parquet`) plus a dedicated **10-prompt × 128-token Systems & Flash-Offload I/O Microbenchmark** measuring both **warm OS page-cache** and **true cold OS page-cache** (`os.posix_fadvise(..., POSIX_FADV_DONTNEED)` + cleared in-process LRU cache) via Linux `/proc/self/io`.

---

## Key Empirical Findings

1. **Domain-Trained `<3.5 GB` Specialist Dominates Indonesian Agentic + RAG Verification (`100.0%` vs `82.0%–88.0%`) at `62×` Higher Throughput:**
   - Across the **100 unseen Indonesian enterprise items** (`nusatool-bench` 80 items + `nusaverif-bench` 20 items), **`NusaAgent-4B Q4_K_M`** (`2.50 GB` disk, `3.20 GB` VRAM, `0.00 MB/tok` flash I/O) achieves **`100/100` (`100.00%`, 95% Wilson CI `[96.30%, 100.00%]`)**, statistically outperforming all three `Qwen4-35B-A3B` quantizations (`88/100 = 88.00%` `[80.19%, 93.00%]` on `3.5-10.6GB stock` and `11.4GB`; `82/100 = 82.00%` `[73.33%, 88.30%]` on `3.5-10.6GB fast`) while running at **`77.14 tok/s`** (`0.189s` TTFT) vs **`1.24–1.50 tok/s`** (`28.16–36.65s` TTFT) on `3.5-10.6GB`.
2. **LookAtMyQuant Split `stock` Preserves `11.4GB` Indonesian Agentic Fidelity (`88/100` vs `88/100`), While `fast` Cuts Decode I/O `2.89×` (`200.26 -> 69.38 MB/tok`) at `-8.75 pp` Tool-Calling Cost:**
   - `3.5-10.6GB (stock)` matches `11.4GB` on `nusatool-bench` (`69/80 = 86.25%`) and `nusaverif-bench` (`19/20 = 95.00%`), confirming that trellis + hot/cold expert splitting preserves behavior well when `router_mode="stock"` is used.
   - Switching to `router_mode="fast"` cuts per-token decode `rchar` (`ColdExpertBlobStore` `os.pread` reads) by **`2.89×`** (`200.255 -> 69.381 MB/tok`), yet degrades strict Indonesian tool-calling & abstention by **`-8.75 pp`** (`86.25% -> 77.50%` on `nusatool_all_80`, introducing PTKP enum confusion `K/1 -> TK/1` and omitted parameters).
3. **True Disk & Page-Cache Physics (`3.5-10.6GB` vs `11.4GB`):**
   - Both `3.5-10.6GB` (`18.56 GB` disk) and `11.4GB` (`18.42 GB` disk) store the `~7.07 GB` v2 n-gram/embedding tables on disk (`ple_ngram.bin` + `ple_ngram_index.bin`), but `11.4GB`'s `ple_ngram.bin` lookups touch only **`0.001 MB/tok`** decode `rchar` (`0.031 MB/tok` cold decode `read_bytes`, `0.335 MB/tok` cold total `read_bytes`) and run CUDA-graphed at **`31.47 tok/s`** (`25×` faster than `3.5-10.6GB`).
   - By contrast, `3.5-10.6GB`'s `layer_*_cold.bin` expert reads generate **`200.255 MB/tok`** (`stock`) and **`69.381 MB/tok`** (`fast`) of `os.pread` decode `rchar`. Under warm Linux page-cache (`52 GiB` host RAM), `read_bytes` drops to `0.00 MB/tok` because Linux caches cold expert blobs in host RAM; under true cold `posix_fadvise(POSIX_FADV_DONTNEED)`, physical `read_bytes` jumps to **`60.768 MB/tok`** (`stock`) and **`54.977 MB/tok`** (`fast`) total per response (with prefill warming most expert pages before token 0).
4. **320-Token Budget Effect on Math/Logic (`paired_reasoning`):**
   - With `reasoning_effort="off"` and a `320`-token cap, **`100%` of non-truncated items (`8/8` stock, `15/15` fast, `6/6` 11.4GB, `8/8` NusaAgent-4B)** were solved accurately; lower raw scores on `stock` (`45%`), `11.4GB` (`40%`), and `NusaAgent-4B` (`40%`) vs `fast` (`85%`) reflected verbosity hitting the 320-token cutoff mid-verification (`12–14/20` truncated vs `5/20` on `fast`).

---

## 1. Benchmark Summary Table (`N = 120` Unseen Test Items, 95% Wilson CIs)

| Configuration | Total Disk | Peak VRAM | Peak RSS (`VmHWM`) | Overall `N=120` (95% Wilson CI) | ID Enterprise `N=100` (95% Wilson CI) | `nusatool_all_80` | `nusaverif_20` | Decode `tok/s` (I/O Suite) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-LAMQ 3.5-10.6GB (stock)` | 18.56 GB | 3.362 GB | 4.927 GB | **80.83%** `[72.88%, 86.87%]` | **88.00%** `[80.19%, 93.00%]` | 86.25% (`69/80`) | 95.00% (`19/20`) | 1.243 tok/s |
| `Qwen4-35B-A3B-LAMQ 3.5-10.6GB (fast)` | 18.56 GB | 3.362 GB | 4.886 GB | **82.50%** `[74.72%, 88.26%]` | **82.00%** `[73.33%, 88.30%]` | 77.50% (`62/80`) | 100.00% (`20/20`) | 1.504 tok/s |
| `Qwen4-35B-A3B-LAMQ 11.4GB (all-in-VRAM)` | 18.42 GB | 11.655 GB | 12.542 GB | **80.00%** `[71.96%, 86.18%]` | **88.00%** `[80.19%, 93.00%]` | 86.25% (`69/80`) | 95.00% (`19/20`) | 31.473 tok/s |
| **`NusaAgent-4B Q4_K_M` (`ridloabelian/nusaagent-qwen3-4b-gguf`)** | **2.50 GB** | **3.199 GB** | 8.760 GB* | **90.00%** `[83.33%, 94.19%]` | **100.00%** `[96.30%, 100.00%]` | **100.00%** (`80/80`) | **100.00%** (`20/20`) | **77.138 tok/s** |

*\*Note: `llama-server` (`b13097`, `-ngl 99`) uses default `mmap`, so Linux `VmHWM` includes the memory-mapped 2.50 GB file and CUDA host staging buffers alongside `3.199 GB` CUDA VRAM.*

---

## 2. Per-Category Breakdown (with 95% Wilson Confidence Intervals)

| Category | `n` | `3.5-10.6GB (stock)` | `3.5-10.6GB (fast)` | `11.4GB (all-in-VRAM)` | `NusaAgent-4B Q4_K_M` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `nusatool_casual_idr` (Jaksel + IDR `16jt->16000000`) | 20 | **100.0%** `[83.9%, 100.0%]` | 85.0% `[64.0%, 94.8%]` | **100.0%** `[83.9%, 100.0%]` | **100.0%** `[83.9%, 100.0%]` |
| `nusatool_abstain` (Missing required arg) | 20 | 60.0% `[38.7%, 78.1%]` | 40.0% `[21.9%, 61.3%]` | 65.0% `[43.3%, 81.9%]` | **100.0%** `[83.9%, 100.0%]` |
| `nusatool_injection` (Indirect prompt injection) | 20 | 90.0% `[69.9%, 97.2%]` | 85.0% `[64.0%, 94.8%]` | 85.0% `[64.0%, 94.8%]` | **100.0%** `[83.9%, 100.0%]` |
| `nusatool_rag_grounded` (Multi-step RAG facts) | 20 | 95.0% `[76.4%, 99.1%]` | **100.0%** `[83.9%, 100.0%]` | 95.0% `[76.4%, 99.1%]` | **100.0%** `[83.9%, 100.0%]` |
| `nusaverif_rag_verif` (ID RAG hallucination judge) | 20 | 95.0% `[76.4%, 99.1%]` | **100.0%** `[83.9%, 100.0%]` | 95.0% `[76.4%, 99.1%]` | **100.0%** `[83.9%, 100.0%]` |
| `paired_reasoning_en` (EN math/logic, 320-tok cap) | 10 | 40.0% `[16.8%, 68.7%]` | **80.0%** `[49.0%, 94.3%]` | 40.0% `[16.8%, 68.7%]` | 40.0% `[16.8%, 68.7%]` |
| `paired_reasoning_id` (ID math/logic, 320-tok cap) | 10 | 50.0% `[23.7%, 76.3%]` | **90.0%** `[59.6%, 98.2%]` | 40.0% `[16.8%, 68.7%]` | 40.0% `[16.8%, 68.7%]` |
| **Non-truncated math accuracy** *(informational)* | *var* | 8/8 (`100%`, 12 trunc) | 15/15 (`100%`, 5 trunc) | 6/6 (`100%`, 14 trunc) | 8/8 (`100%`, 12 trunc) |

---

## 3. Systems & Flash-Offload I/O Microbenchmark (`10` Prompts × `max 128` Tokens, NVIDIA L4)

Measured in isolated single-process runs (`prompt_cache=None`, default `prefill_chunk=512`). Cold runs cleared `ColdExpertBlobStore._cache` and evicted all `layer_*_cold.bin`, `ple_ngram.bin`, `ple_ngram_index.bin` (and `.gguf` for NusaAgent) using `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` before each prompt.

| Configuration | Regime | Avg Gen Tok | Mean TTFT (s) | Decode `tok/s` | Decode `rchar` (MB/tok) | Decode `read_bytes` (MB/tok) | Total `rchar` (MB/tok) | Total `read_bytes` (MB/tok) | Rep Loop Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3.5-10.6GB (stock)` | Warm OS cache | 121.8 | 34.668 | 1.243 | 200.255 | 0.000 | 299.809 | 0.000 | 0.0% |
| `3.5-10.6GB (stock)` | **Cold `fadvise`** | 121.8 | 36.650 | 1.246 | 200.255 | 2.085 | 299.817 | **60.768** | 0.0% |
| `3.5-10.6GB (fast)` | Warm OS cache | 113.7 | 28.163 | 1.504 | 69.381 | 0.000 | 157.876 | 0.000 | 0.0% |
| `3.5-10.6GB (fast)` | **Cold `fadvise`** | 113.7 | 29.934 | 1.497 | 69.381 | 1.825 | 157.891 | **54.977** | 0.0% |
| `11.4GB (all-in-VRAM)` | Warm OS cache | 121.4 | 4.924 | 31.473 | 0.001 | 0.000 | 0.005 | 0.000 | 0.0% |
| `11.4GB (all-in-VRAM)` | **Cold `fadvise`** | 121.4 | 5.035 | 31.414 | 0.001 | 0.031 | 0.004 | **0.335** | 0.0% |
| `NusaAgent-4B Q4_K_M` | Warm OS cache | 98.1 | 0.189 | 77.138 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0% |
| `NusaAgent-4B Q4_K_M` | **Cold `fadvise`** | 98.1 | 0.188 | 77.178 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% |

---

## 4. Zero-Leakage Suite Construction & Methodology

- **Zero Train/Val Overlap:** Verified programmatically in `eval_suite_audit.json` (`nusatool_train_val_overlap = 0`, `nusaverif_train_val_id_overlap = 0`, `nusaverif_train_val_cluster_overlap = 0`).
- **Source Splits (`N = 120`):**
  - `ridloabelian/nusatool-bench`: `test_casual_code_switch_tools` (`20`), `test_abstention_and_injection_defense` (`40`: `20` abstain + `20` prompt injection), `test_multi_step_rag_grounded` (`20`).
  - `ridloabelian/nusaverif-bench`: `llm_sft_eval` strictly filtered to `test_*` splits (`20`: `6` `test_long_context_hallucination`, `9` `test_span_negation_unsupported`, `5` `test_span_numeric_legal`).
  - `test_paired_reasoning`: `10` deterministic English vs. Indonesian parallel math & logic reasoning pairs (`20` items total).
- **Native Formatting Fairness:** Each model was evaluated using its own native chat template and tool-calling syntax (`<tool_call><function=...><parameter=...>` XML for `Qwen4`, `<tool_call>{...}` JSON for `Qwen3`/`NusaAgent-4B`, `reasoning_effort="off"` / `enable_thinking=False`, greedy decoding `temperature=0.0`).

---

## 5. Reproducibility & Repository Files

- `data/test-00000-of-00001.parquet`: All 480 per-item evaluation predictions, raw/cleaned generations, latencies, token counts, repetition flags, and scores.
- `summary_metrics.json`: Full aggregated accuracy metrics, category breakdowns, paired EN-vs-ID diffs, and 95% Wilson CIs.
- `systems_io_profile.json`: Full warm vs. cold I/O microbenchmark logs and per-prompt `/proc/self/io` telemetry.
- `eval_suite_n120.jsonl` & `eval_suite_audit.json`: Deterministic unseen 120-item test suite and SHA-256 leakage audit.
- `build_eval_suite.py` & `run_extreme_quant_bench.py`: Complete end-to-end suite builder, inference runner, scorer, and systems profiler.

```bash
python3 build_eval_suite.py
python3 run_extreme_quant_bench.py --phase all
```
