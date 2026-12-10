---
title: Local LLM & Flash-Offload Reality Checker
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Flash-Offload I/O, KV Sizer & 95% Wilson CI Quant Auditor
tags:
  - local-llm
  - quantization
  - flash-offload
  - moe
  - gguf
  - wilson-ci
  - hardware-sizer
---

# Local LLM & Flash-Offload Reality Checker (`ridloabelian/quant-reality-checker`)

Zero-server (`$0` static) diagnostic Space for auditing extreme-quantization and flash-offloaded open-weight LLMs against real hardware physics, memory ceilings, silent capability removals, and sampling uncertainty.

## Capabilities

1. **Live Hugging Face Repo & Manifest Inspector (Client-Side Fetch):** Queries `huggingface.co/api/models/<repo>`, `config.json`, and `manifest.json` directly in the browser (with resilient offline presets) to separate **Resident RAM Weights**, **Cold Flash Streamed Weights** (`cold_experts_gb` + `ple_gb`), and **Total Disk Footprint** (`total_disk_gb`).
2. **Flash-Offload I/O & Hardware Physics Simulator:** Simulates random-I/O `tok/s` ceilings, wall-clock decode throughput, GB read from NAND flash per 1,000-token response, and thermal/controller amplification across **10 real hardware profiles** (Budget Android 6 GB UFS 2.2 through Workstation RTX 4090 24 GB).
3. **Context Window & OS Memory Sizer:** Interactive `2K` → `1M` context slider modeling hybrid **Gated DeltaNet + Sparse/Full Attention** (`qwen4_moe`), **Looped SWA + Global Attention** (`inkling2_loop`), and **Standard Dense GQA** (`qwen3`), flagging `RUNS IN RAM`, `FLASH-IO BOTTLENECKED`, or `OOM / JETSAM KILL`.
4. **Silent Capability Diff & 95% Wilson Score CI Calculator:** Flags stripped `vision_config` towers, mobile runtime gaps (`qwen4_moe` vs `runtime_swift`/Android), and `--codec latin` vocabulary pruning, paired with an interactive SVG forest plot of exact **95% Wilson Score Confidence Intervals**.
5. **Empirical Audit Matrix (`data/empirical_audit.json`):** Ships v2 with verified manifest/config inspections, NVIDIA L4 `/proc/self/io` warm-vs-cold measurements (`ridloabelian/extreme-quant-reality-bench`), and sub-2 GB mixed-precision Pareto evaluations (`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`).

## Companion Spaces & Artifacts

- **Sovereign Local LLM Auditor:** [`ridloabelian/sovereign-local-llm-auditor`](https://huggingface.co/spaces/ridloabelian/sovereign-local-llm-auditor)
- **NusaStack Unified Playground:** [`ridloabelian/nusastack-playground`](https://huggingface.co/spaces/ridloabelian/nusastack-playground)
- **NusaAgent-4B Playground & GGUFs:** [`ridloabelian/nusaagent-playground`](https://huggingface.co/spaces/ridloabelian/nusaagent-playground) · [`ridloabelian/nusaagent-qwen3-4b-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf) · [`ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf)
- **Empirical Benchmark Dataset:** [`ridloabelian/extreme-quant-reality-bench`](https://huggingface.co/datasets/ridloabelian/extreme-quant-reality-bench)

## Local Verification

```bash
python3 verify_space.py
```
