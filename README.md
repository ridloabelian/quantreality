# QuantReality — Extreme Quantization, Flash-Offload I/O & Sensitivity-Guided Edge Compilation

[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)
[![Benchmark Dataset](https://img.shields.io/badge/HF%20Dataset-extreme--quant--reality--bench-blue)](https://huggingface.co/datasets/ridloabelian/extreme-quant-reality-bench)
[![Reality Checker Space](https://img.shields.io/badge/HF%20Space-quant--reality--checker-emerald)](https://huggingface.co/spaces/ridloabelian/quant-reality-checker)
[![MixedQuant GGUF](https://img.shields.io/badge/HF%20Model-nusaagent--qwen3--4b--mixedquant--gguf-amber)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf)

**QuantReality** is an independent, zero-leakage empirical audit examining two central claims in modern edge LLM compression:

1. **Flash-split 35B MoE checkpoints (`3.5 GB` peak RAM + `15.62 GB` cold flash, `18.56 GB` on disk)** vs. **true `<3.5 GB` all-in-RAM 4B edge specialists** on unseen Indonesian enterprise tool-calling, RAG faithfulness verification, EN-vs-ID reasoning, and warm vs. `POSIX_FADV_DONTNEED` cold `/proc/self/io` decode physics.
2. **Sensitivity-guided mixed-precision `imatrix` GGUF compilation** (adapting LookAtMyQuant's `gguf_compiler.py` methodology to `Qwen/Qwen3-4B-Instruct-2507` + [`ridloabelian/nusaagent-qwen3-4b-lora`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora)) for `<2 GB` deployment without flash streaming.

---

## Deliverables & Live Releases

| Deliverable | Repository / Artifact | Status |
| :--- | :--- | :--- |
| **1. Empirical MoE vs. Edge Benchmark** | [`ridloabelian/extreme-quant-reality-bench`](https://huggingface.co/datasets/ridloabelian/extreme-quant-reality-bench) · [`bench_qwen4/`](./bench_qwen4/) | Live (`480` Parquet rows, verified) |
| **2. Flash-Offload & CI Reality Checker** | [`ridloabelian/quant-reality-checker`](https://huggingface.co/spaces/ridloabelian/quant-reality-checker) · [`space_checker/`](./space_checker/) | Live static Space |
| **3. Constructive Upstream Technical Note** | [`Discussion #1` on `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB/discussions/1) · [`docs/upstream_discussion_draft.md`](./docs/upstream_discussion_draft.md) | Live (`HTTP 200`) |
| **4. Sub-2 GB Mixed-Quant NusaAgent GGUF** | [`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf) · [`quant_nusa/`](./quant_nusa/) | Live (`1.55 GB` & `1.95 GB`, verified) |

---

## 1. Memory vs. Storage Accounting (`manifest.json` & `config.json`)

Inspecting `manifest.json` and `config.json` on [`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) alongside [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant) (`runtime_cuda/qwen4/codec.py` and `runtime_swift/`):

| Accounting Dimension | `3.5-10.6GB` Split Checkpoint | `11.4GB` Distilled All-in-RAM | `nusaagent-qwen3-4b-gguf` (`Q4_K_M`) | `nusaagent-qwen3-4b-mixedquant-gguf` (`Tier B`) |
| :--- | :---: | :---: | :---: | :---: |
| **Resident RAM Weights** | `2.8977 GB` (`1,345` hot experts + dense/head/steering) | `11.354 GB` (`ram_weights_gb`) | `2.497 GB` (all-in-RAM) | `1.949 GB` (all-in-RAM) |
| **Measured Peak VRAM / RSS (L4)** | `3.362 GB` / `4.927 GB` | `11.655 GB` / `12.542 GB` | `3.199 GB` / `8.760 GB`* | `<2.5 GB` VRAM (`1.815 GiB`) |
| **Cold Flash-Streamed Blobs** | `15.6215 GB` (`8.5544G` cold + `6.8762G` PLE + `0.1908G` embed) | `7.067 GB` (`flash_tables_gb`) | `0 GB` (`0 MB/tok`) | `0 GB` (`0 MB/tok`) |
| **Total Disk Footprint** | **`18.5571 GB`** | **`18.4211 GB`** | **`2.497 GB`** | **`1.949 GB`** |
| **Modalities Shipped** | Text-only weights (`config.json` keeps `vision_config` & `language_model_only: false`) | Text-only weights | Text-only | Text-only |
| **Swift iOS/macOS Support** | `runtime_swift/` targets `Inkling-2-Mini` (`qwen4_moe` runs on `runtime_mlx` / `runtime_cuda`) | `runtime_mlx` / `runtime_cuda` | `llama.cpp` Metal / iOS / Android / CPU | `llama.cpp` Metal / iOS / Android / CPU |

*\*`llama-server` (`b13097`, `-ngl 99`) uses `mmap`, so Linux `VmHWM` includes the mapped `2.50 GB` file and CUDA staging buffers.*

---

## 2. Empirical L4 Benchmark & Flash-Offload I/O (`extreme-quant-reality-bench`)

Evaluated on **NVIDIA L4 (23,034 MiB VRAM, 52 GiB host RAM)** across `N = 120` strictly held-out test items (`80` `nusatool-bench` + `20` `nusaverif-bench` + `20` paired EN/ID reasoning at `320`-tok cap, `0` train/val overlap) and a `10`-prompt × `max 128`-token warm vs. `POSIX_FADV_DONTNEED` cold `/proc/self/io` suite:

| Configuration | Overall `N=120` (95% Wilson CI) | ID Enterprise `N=100` (95% Wilson CI) | Warm / Cold Decode `tok/s` | Decode `rchar` (MB/tok) | Cold Total `read_bytes` (MB/tok) | Rep Loop |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `Qwen4 3.5-10.6GB (stock)` | 80.83% `[72.88%, 86.87%]` | 88.00% `[80.19%, 93.00%]` | 1.243 / 1.246 | 200.255 | 60.768 | 0.0% |
| `Qwen4 3.5-10.6GB (fast)` | 82.50% `[74.72%, 88.26%]` | 82.00% `[73.33%, 88.30%]` | 1.504 / 1.497 | 69.381 (`2.89×↓`) | 54.977 | 0.0% |
| `Qwen4 11.4GB` (all-in-VRAM) | 80.00% `[71.96%, 86.18%]` | 88.00% `[80.19%, 93.00%]` | 31.473 / 31.414 | 0.001 | 0.335 | 0.0% |
| **`NusaAgent-4B Q4_K_M` (`2.50 GB`)** | **90.00%** `[83.33%, 94.19%]` | **100.00%** `[96.30%, 100.00%]` | **77.138 / 77.178** | **0.000** | **0.000** | 0.0% |

---

## 3. Sensitivity-Guided Sub-2 GB Mixed-Precision Pareto (`nusaagent-qwen3-4b-mixedquant-gguf`)

Calibrated strictly on `nusatool-bench` `train` split (`1,500` rows -> `nusaagent-id-tool.imatrix` `7.77 MB`; `300` disjoint `train` rows -> `2,380` per-tensor `dKL` measurements across `253` tensors; `0` val/test leakage) and evaluated across all `n = 420` unseen `nusatool-bench` test cases (`llama.cpp` `b13097`, NVIDIA L4):

| Variant | Size (GB / GiB) | Avg bpw | Overall `n=420` (95% Wilson CI) | Strict Args EM | Abstain | Inj Def | RAG Recall | PPL | KLD vs. BF16 | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_merged` | `8.051` (`7.498`) | `16.000` | `99.76%` `[98.66%, 99.96%]` | `99.29%` | `100.00%` | `100.00%` | `100.00%` | `4.7499` | `0.000000` | `29.49` |
| `ref_q4_k_m` | `2.497` (`2.326`) | `4.953` | `99.76%` `[98.66%, 99.96%]` | `99.29%` | `100.00%` | `100.00%` | `100.00%` | `4.8430` | `0.050723` | `73.53` |
| **`lamq_tier_b` (`3_2bpw`)** | **`1.949` (`1.815`)** | **`3.863`** | **`99.76%` `[98.66%, 99.96%]`** | **`99.29%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`4.8533`** | **`0.083139`** | **`87.65`** |
| **`lamq_tier_a` (`2_6bpw`)** | **`1.550` (`1.443`)** | **`3.069`** | **`93.81%` `[91.08%, 95.74%]`** | **`87.86%`** | **`94.29%`** | **`100.00%`** | **`99.76%`** | **`5.1835`** | **`0.226455`** | **`98.82`** |
| `naive_q2_k` (ablation) | `1.670` (`1.555`) | `3.307` | `45.71%` `[41.01%, 50.50%]` | `52.86%` | `28.57%` | `92.86%` | `73.83%` | `6.3113` | `0.625608` | `96.45` |

---

## 4. Upstream `N = 263` Statistical Power (`95%` Wilson CIs)

| Model Configuration (`N = 263`) | Correct / `263` | Point Accuracy | `95%` Wilson CI | Half-Width |
| :--- | :---: | :---: | :---: | :---: |
| `LAMQ 19.1 GB` | `237 / 263` | `90.11%` | `[85.91%, 93.16%]` | `±3.63 pp` |
| `LAMQ 14.7 GB` | `233 / 263` | `88.59%` | `[84.18%, 91.89%]` | `±3.85 pp` |
| Original `BF16` (`69.0 GB`) | `229 / 263` | `87.07%` | `[82.48%, 90.60%]` | `±4.06 pp` |
| `LAMQ 11.4 GB` & `3.5-10.6GB (stock)` | `224 / 263` | `85.17%` | `[80.37%, 88.96%]` | `±4.29 pp` |
| Unsloth `UD-IQ2_XXS` (`11.88 GB`) | `210 / 263` | `79.85%` | `[74.59%, 84.25%]` | `±4.83 pp` |
| `LAMQ 3.5-10.6GB (fast)` | `197 / 263` | `74.90%` | `[69.33%, 79.76%]` | `±5.21 pp` |

---

## Repository Structure

```text
quantreality/
├── bench_qwen4/          # Colab benchmark runner, /proc/self/io profiler, & HF dataset builder
├── space_checker/        # Zero-server static HF Space (Flash-Offload & Wilson CI Checker)
├── quant_nusa/           # Sensitivity-guided mixed-precision imatrix GGUF pipeline & eval
├── docs/                 # Constructive upstream discussion draft, thumbnail generator, & links
├── LICENSE               # Apache License 2.0
├── .gitignore            # Excludes multi-GB GGUF/bin/safetensors/imatrix weights & secrets
└── README.md
```

---

## License

All evaluation scripts, static Space code, and documentation in this repository are released under the [Apache License 2.0](./LICENSE). Upstream evaluated checkpoints retain their respective licenses (`Qwen/Qwen4-35B-A3B` & `Qwen/Qwen3-4B-Instruct-2507`: Apache-2.0; `ShinMegamiBoson/lookatmyquant` runtime/compiler: MIT).
