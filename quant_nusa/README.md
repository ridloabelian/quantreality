---
language:
  - id
  - en
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen3-4B-Instruct-2507
  - ridloabelian/nusaagent-qwen3-4b-lora
base_model_relation: quantized
datasets:
  - ridloabelian/nusatool-bench
tags:
  - gguf
  - imatrix
  - mixed-precision
  - lookatmyquant
  - knapsack-quantization
  - indonesian
  - agent
  - tool-calling
  - qwen3
  - ollama
  - llama-cpp
---

# NusaAgent-4B LookAtMyQuant Mixed-Precision GGUF (`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`)

**Ultra-compact sub-2 GB mixed-precision GGUFs** of [`NusaAgent-4B`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora) (`Qwen/Qwen3-4B-Instruct-2507` + merged BF16 LoRA) engineered with [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)'s **per-tensor KL sensitivity measurement + dynamic-programming knapsack bit allocation** and a **strictly zero-leakage Indonesian tool-calling `imatrix`**.

*(Bahasa Indonesia)* Quantisasi **mixed-precision di bawah 2 GB** untuk **NusaAgent-4B** menggunakan pengukuran sensitivitas KL divergence per-tensor (`gguf_compiler.py`) dan optimasi knapsack + `llama-imatrix` yang dikalibrasi murni pada split `train` [`ridloabelian/nusatool-bench`](https://huggingface.co/datasets/ridloabelian/nusatool-bench) (**0 kebocoran data validasi/uji**).

---

## Key Results — Unseen `ridloabelian/nusatool-bench` Pareto Evaluation (`n = 420`)

Evaluated identically across all `420` unseen test cases (`test_casual_code_switch_tools`, `test_multi_step_rag_grounded`, `test_abstention_and_injection_defense`) with `llama.cpp` `b13097` on NVIDIA L4 GPU:

| Model / Variant | Size (GB / GiB) | Avg Weight bpw | Overall Success (95% Wilson CI) | Strict Args EM | Abstention Acc | Injection Defense | RAG Fact Recall | Unseen PPL | KLD vs BF16 | Decode tok/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BF16 LoRA PyTorch Ref (`nusaagent-qwen3-4b-lora`) | ~8.05 GB (BF16) | 16.000 | 99.76% | 99.29% | 100.00% | 100.00% | 100.00% | — | 0.0000 | — |
| Merged `BF16` GGUF (`llama.cpp` ceiling) | 8.05 GB (7.50 GiB) | 16.000 | 99.76% [98.66%, 99.96%] | 99.29% | 100.00% | 100.00% | 100.00% | 4.7499 | 0.0 | 29.49 |
| Reference `Q4_K_M` (`nusaagent-qwen3-4b-gguf`) | 2.50 GB (2.33 GiB) | 4.953 | 99.76% [98.66%, 99.96%] | 99.29% | 100.00% | 100.00% | 100.00% | 4.843 | 0.050723 | 73.53 |
| **LAMQ Mixed Tier B (`3_2bpw`)** | 1.95 GB (1.82 GiB) | 3.863 | 99.76% [98.66%, 99.96%] | 99.29% | 100.00% | 100.00% | 100.00% | 4.8533 | 0.083139 | 87.65 |
| **LAMQ Mixed Tier A (`2_6bpw`)** | 1.55 GB (1.44 GiB) | 3.069 | 93.81% [91.08%, 95.74%] | 87.86% | 94.29% | 100.00% | 99.76% | 5.1835 | 0.226455 | 98.82 |
| Naive Uniform `Q2_K` (No imatrix ablation) | 1.67 GB (1.55 GiB) | 3.307 | 45.71% [41.01%, 50.50%] | 52.86% | 28.57% | 92.86% | 73.83% | 6.3113 | 0.625608 | 96.45 |

### Controlled Ablation Takeaways
- **Matched-size Sensitivity-Guided Mixed vs Naive `Q2_K`:** At **1.55 GB** vs Naive `Q2_K`'s **1.67 GB** (`-0.120 GB`), **LAMQ Mixed Tier A** shifts overall agent task success by **`+48.10 percentage points`** and strict Rupiah/JSON argument exact match by **`+35.00 pp`**.
- **Sub-2 GB Tier B vs Reference `Q4_K_M`:** **LAMQ Mixed Tier B** shrinks disk/RAM footprint by **`21.9%`** (**1.95 GB** / **1.82 GiB** vs **2.50 GB**) while tracking `Q4_K_M` (`+0.00 pp` overall delta).

---

## Sensitivity-Guided Bit Allocation & Zero-Leakage Calibration

1. **Zero-Leakage Calibration (`nusaagent-id-tool.imatrix`):**
   - Sourced **strictly from `ridloabelian/nusatool-bench` `train` split only** (`1800` total train rows; `0` validation rows, `0` test rows; verified `0` entity/doc/query overlap).
   - Disjoint train split: **`1500`** rows rendered via Qwen3 ChatML + 18 JSON tool schemas (covering casual Indonesian, Jaksel code-switching, IDR shorthand like `16jt` / `2.5M`, missing-argument abstention, indirect prompt injection defense, and grounded RAG) for `llama-imatrix` (`--parse-special --process-output`, `256` chunks × `512` tokens); **`300`** separate `train`-only rows (`16 × 512` token windows) reserved strictly for per-tensor KL sensitivity measurement.
2. **Per-Tensor KL Sensitivity & DP Knapsack Allocation:**
   - Every quantizable tensor across all 36 decoder layers + `token_embd.weight` (`253` tensors total) was individually dequantized from pure `llama.cpp` candidate builds (`IQ2_XS, IQ3_XXS, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0`) and swapped into the BF16 model to measure exact `dKL` on held-out `train` calibration windows.
   - An exact dynamic-programming knapsack (`100,000` budget cells) allocates higher precision (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) to sensitive `token_embd`, `attn_v`, `attn_output`, and boundary layers, while compressing low-sensitivity interior `ffn_gate` / `ffn_up` / `ffn_down` matrices to `IQ2_XS` / `IQ3_XXS` / `Q2_K` / `Q3_K`.

### Mean Allocated Bits-Per-Weight by Tensor Role

| Tensor Role | Tier A (`2_6bpw`, 1.55 GB) | Tier B (`3_2bpw`, 1.95 GB) |
| :--- | :--- | :--- |
| `attn_k` | 4.113 bpw | 4.861 bpw |
| `attn_output` | 2.866 bpw | 3.715 bpw |
| `attn_q` | 3.068 bpw | 3.675 bpw |
| `attn_v` | 4.290 bpw | 4.875 bpw |
| `ffn_down` | 3.030 bpw | 3.800 bpw |
| `ffn_gate` | 2.977 bpw | 3.543 bpw |
| `ffn_up` | 3.049 bpw | 4.009 bpw |
| `token_embd` | 3.062 bpw | 4.250 bpw |

- **Tier A Tensor Histogram:** `{"IQ4_XS": 54, "IQ3_XXS": 123, "Q2_K": 8, "Q5_K": 1, "IQ2_XS": 30, "Q4_K": 15, "Q3_K": 22}` (`0` mismatch vs plan)
- **Tier B Tensor Histogram:** `{"Q5_K": 36, "IQ4_XS": 107, "IQ3_XXS": 58, "Q3_K": 29, "Q4_K": 21, "IQ2_XS": 1, "Q2_K": 1}` (`0` mismatch vs plan)

---

## Repository Files & Integrity

| File | Description | SHA-256 (prefix) |
| :--- | :--- | :--- |
| `nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf` | Sub-2 GB Mixed-Precision Tier B (1.949 GB / 1.815 GiB) | `54480e2b80ba251d...` |
| `nusaagent-qwen3-4b-lamq-mixed-2_6bpw.gguf` | Ultra-Compact Mixed-Precision Tier A (1.550 GB / 1.443 GiB) | `a3198c62c34039a4...` |
| `nusaagent-id-tool.imatrix` | Domain-calibrated Indonesian tool-calling importance matrix (`train` split only) | `0f52950f00ce2194...` |
| `sensitivity_allocation_plan.json` | Full per-role sensitivity summary & per-layer DP knapsack allocation plan | `0279cbb4b393756e...` |
| `pareto_eval_metrics.json` | Full `n=420` unseen benchmark results, 95% Wilson CIs, PPL, KLD & `tok/s` | `4e9dbed9069287c5...` |
| `Modelfile` | Ready-to-run Ollama Modelfile targeting `nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf` | `368aed987f25bff2...` |
| `checksums.sha256` | Full SHA-256 manifest for every artifact | — |

---

## Quick Start (`llama.cpp` & Ollama)

### `llama.cpp` (`llama-server` / `llama-cli`)
```bash
# Tier B (~1.95 GB, recommended sub-2 GB quality/size balance)
llama-server -hf ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf:nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf --ctx-size 8192

# Tier A (~1.58 GB, ultra-compact edge deployment)
llama-server -hf ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf:nusaagent-qwen3-4b-lamq-mixed-2_6bpw.gguf --ctx-size 8192
```

### Ollama
```bash
huggingface-cli download ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf Modelfile --local-dir ./nusaagent-mixed
cd nusaagent-mixed
ollama create nusaagent-mixed -f Modelfile
ollama run nusaagent-mixed "Hitungin PPh 21 karyawan status K/0 gaji 16jt punya NPWP"
```

---

## Related Links & Acknowledgments
- **Base Model:** [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- **LoRA Adapter:** [`ridloabelian/nusaagent-qwen3-4b-lora`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora)
- **Standard GGUFs:** [`ridloabelian/nusaagent-qwen3-4b-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf)
- **Benchmark Dataset:** [`ridloabelian/nusatool-bench`](https://huggingface.co/datasets/ridloabelian/nusatool-bench)
- **Methodology Reference:** [LookAtMyQuant (`gguf_compiler.py`)](https://github.com/ShinMegamiBoson/lookatmyquant)
