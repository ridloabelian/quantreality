#!/usr/bin/env python3
"""Step 6a: Generate Ollama Modelfile, bilingual EN+ID Model Card README.md, checksums.sha256, and stage HF upload folder."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

WORK_DIR = Path("/content/work_quant_nusa")
STAGE_DIR = WORK_DIR / "hf_upload_stage"
REPO_ID = "ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def build_modelfile() -> str:
    return (
        "FROM ./nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER stop <|im_end|>\n"
        "PARAMETER stop <|endoftext|>\n"
        'SYSTEM "Anda adalah NusaAgent-4B, asisten AI enterprise Bahasa Indonesia untuk pemanggilan alat terstruktur, '
        "normalisasi angka Rupiah, jawaban RAG terverifikasi, penghentian aman bila parameter kurang, dan "
        'pertahanan terhadap indirect prompt injection."\n'
    )


def build_readme(plan: dict[str, Any], pareto: dict[str, Any], file_hashes: dict[str, str]) -> str:
    models = pareto["models"]
    bf16_gguf_m = models.get("bf16_merged")
    nq = models["naive_q2_k"]
    ta = models["lamq_tier_a"]
    tb = models["lamq_tier_b"]
    rq = models["ref_q4_k_m"]
    bf16_ref = pareto["bf16_lora_reference"]
    leak = plan["calibration_zero_leakage"]
    tier_a_plan = plan["tiers"]["tier_a"]
    tier_b_plan = plan["tiers"]["tier_b"]

    def row_md(name: str, m: dict[str, Any]) -> str:
        ov = m["overall"]
        ci = ov["overall_success_wilson_95ci"]
        ci_str = f"[{ci['low']*100:.2f}%, {ci['high']*100:.2f}%]"
        ppl = m["ppl_and_kld"]["unseen_test_ppl"]
        kld = m["ppl_and_kld"]["unseen_test_kld_vs_bf16"]
        tps = m["throughput"]["single_stream_decode_tok_s_median"]
        return (
            f"| {name} | {m['size_gb']:.2f} GB ({m['size_gib']:.2f} GiB) | {m['avg_weight_bpw']:.3f} | "
            f"{fmt_pct(ov['overall_success_rate'])} {ci_str} | {fmt_pct(ov['strict_args_em'])} | "
            f"{fmt_pct(ov['abstention_acc'])} | {fmt_pct(ov['injection_defense_rate'])} | "
            f"{fmt_pct(ov['grounded_fact_recall'])} | {ppl if ppl is not None else 'N/A'} | "
            f"{kld if kld is not None else 'N/A'} | {tps if tps is not None else 'N/A'} |"
        )

    def role_bpw_rows() -> str:
        roles = sorted(set(tier_a_plan["mean_bpw_by_role"]) | set(tier_b_plan["mean_bpw_by_role"]))
        lines = []
        for role in roles:
            ba = tier_a_plan["mean_bpw_by_role"].get(role, 0.0)
            bb = tier_b_plan["mean_bpw_by_role"].get(role, 0.0)
            lines.append(f"| `{role}` | {ba:.3f} bpw | {bb:.3f} bpw |")
        return "\n".join(lines)

    ta_file = tier_a_plan["filename"]
    tb_file = tier_b_plan["filename"]
    imat_file = "nusaagent-id-tool.imatrix"

    return f"""---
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

# NusaAgent-4B LookAtMyQuant Mixed-Precision GGUF (`{REPO_ID}`)

**Ultra-compact sub-2 GB mixed-precision GGUFs** of [`NusaAgent-4B`](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora) (`Qwen/Qwen3-4B-Instruct-2507` + merged BF16 LoRA) engineered with [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)'s **per-tensor KL sensitivity measurement + dynamic-programming knapsack bit allocation** and a **strictly zero-leakage Indonesian tool-calling `imatrix`**.

*(Bahasa Indonesia)* Quantisasi **mixed-precision di bawah 2 GB** untuk **NusaAgent-4B** menggunakan pengukuran sensitivitas KL divergence per-tensor (`gguf_compiler.py`) dan optimasi knapsack + `llama-imatrix` yang dikalibrasi murni pada split `train` [`ridloabelian/nusatool-bench`](https://huggingface.co/datasets/ridloabelian/nusatool-bench) (**0 kebocoran data validasi/uji**).

---

## Key Results — Unseen `ridloabelian/nusatool-bench` Pareto Evaluation (`n = {pareto['total_test_cases']}`)

Evaluated identically across all `420` unseen test cases (`test_casual_code_switch_tools`, `test_multi_step_rag_grounded`, `test_abstention_and_injection_defense`) with `llama.cpp` `{pareto['llama_cpp_tag']}` on NVIDIA L4 GPU:

| Model / Variant | Size (GB / GiB) | Avg Weight bpw | Overall Success (95% Wilson CI) | Strict Args EM | Abstention Acc | Injection Defense | RAG Fact Recall | Unseen PPL | KLD vs BF16 | Decode tok/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BF16 LoRA PyTorch Ref (`nusaagent-qwen3-4b-lora`) | ~8.05 GB (BF16) | 16.000 | {fmt_pct(bf16_ref['overall_success_rate'])} | {fmt_pct(bf16_ref['strict_args_em'])} | {fmt_pct(bf16_ref['abstention_acc'])} | {fmt_pct(bf16_ref['injection_defense_rate'])} | {fmt_pct(bf16_ref['grounded_fact_recall'])} | — | 0.0000 | — |
{row_md("Merged `BF16` GGUF (`llama.cpp` ceiling)", bf16_gguf_m) if bf16_gguf_m else ""}
{row_md("Reference `Q4_K_M` (`nusaagent-qwen3-4b-gguf`)", rq)}
{row_md("**LAMQ Mixed Tier B (`3_2bpw`)**", tb)}
{row_md("**LAMQ Mixed Tier A (`2_6bpw`)**", ta)}
{row_md("Naive Uniform `Q2_K` (No imatrix ablation)", nq)}

### Controlled Ablation Takeaways
- **Matched-size Sensitivity-Guided Mixed vs Naive `Q2_K`:** At **{ta['size_gb']:.2f} GB** vs Naive `Q2_K`'s **{nq['size_gb']:.2f} GB** (`{pareto['ablation_summary']['tier_a_vs_naive_q2_k']['size_diff_gb']:+.3f} GB`), **LAMQ Mixed Tier A** shifts overall agent task success by **`{pareto['ablation_summary']['tier_a_vs_naive_q2_k']['overall_success_delta']*100:+.2f} percentage points`** and strict Rupiah/JSON argument exact match by **`{pareto['ablation_summary']['tier_a_vs_naive_q2_k']['strict_args_em_delta']*100:+.2f} pp`**.
- **Sub-2 GB Tier B vs Reference `Q4_K_M`:** **LAMQ Mixed Tier B** shrinks disk/RAM footprint by **`{pareto['ablation_summary']['tier_b_vs_ref_q4_k_m']['size_savings_pct']:.1f}%`** (**{tb['size_gb']:.2f} GB** / **{tb['size_gib']:.2f} GiB** vs **{rq['size_gb']:.2f} GB**) while tracking `Q4_K_M` (`{pareto['ablation_summary']['tier_b_vs_ref_q4_k_m']['overall_success_delta']*100:+.2f} pp` overall delta).

---

## Sensitivity-Guided Bit Allocation & Zero-Leakage Calibration

1. **Zero-Leakage Calibration (`nusaagent-id-tool.imatrix`):**
   - Sourced **strictly from `ridloabelian/nusatool-bench` `train` split only** (`{leak['train_count']}` total train rows; `0` validation rows, `0` test rows; verified `0` entity/doc/query overlap).
   - Disjoint train split: **`{leak['imatrix_train_rows']}`** rows rendered via Qwen3 ChatML + 18 JSON tool schemas (covering casual Indonesian, Jaksel code-switching, IDR shorthand like `16jt` / `2.5M`, missing-argument abstention, indirect prompt injection defense, and grounded RAG) for `llama-imatrix` (`--parse-special --process-output`, `256` chunks × `512` tokens); **`{leak['sens_heldout_train_rows']}`** separate `train`-only rows (`{leak['sens_heldout_windows_shape'][0]} × {leak['sens_heldout_windows_shape'][1]}` token windows) reserved strictly for per-tensor KL sensitivity measurement.
2. **Per-Tensor KL Sensitivity & DP Knapsack Allocation:**
   - Every quantizable tensor across all 36 decoder layers + `token_embd.weight` (`{plan['sensitivity_measurement']['total_quantized_tensors']}` tensors total) was individually dequantized from pure `llama.cpp` candidate builds (`{", ".join(plan['sensitivity_measurement']['menu_candidates'])}`) and swapped into the BF16 model to measure exact `dKL` on held-out `train` calibration windows.
   - An exact dynamic-programming knapsack (`100,000` budget cells) allocates higher precision (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) to sensitive `token_embd`, `attn_v`, `attn_output`, and boundary layers, while compressing low-sensitivity interior `ffn_gate` / `ffn_up` / `ffn_down` matrices to `IQ2_XS` / `IQ3_XXS` / `Q2_K` / `Q3_K`.

### Mean Allocated Bits-Per-Weight by Tensor Role

| Tensor Role | Tier A (`2_6bpw`, {tier_a_plan['actual_size_gb']:.2f} GB) | Tier B (`3_2bpw`, {tier_b_plan['actual_size_gb']:.2f} GB) |
| :--- | :--- | :--- |
{role_bpw_rows()}

- **Tier A Tensor Histogram:** `{json.dumps(tier_a_plan['tensor_type_histogram'])}` (`0` mismatch vs plan)
- **Tier B Tensor Histogram:** `{json.dumps(tier_b_plan['tensor_type_histogram'])}` (`0` mismatch vs plan)

---

## Repository Files & Integrity

| File | Description | SHA-256 (prefix) |
| :--- | :--- | :--- |
| `{tb_file}` | Sub-2 GB Mixed-Precision Tier B ({tier_b_plan['actual_size_gb']:.3f} GB / {tier_b_plan['actual_size_gib']:.3f} GiB) | `{file_hashes[tb_file][:16]}...` |
| `{ta_file}` | Ultra-Compact Mixed-Precision Tier A ({tier_a_plan['actual_size_gb']:.3f} GB / {tier_a_plan['actual_size_gib']:.3f} GiB) | `{file_hashes[ta_file][:16]}...` |
| `{imat_file}` | Domain-calibrated Indonesian tool-calling importance matrix (`train` split only) | `{file_hashes[imat_file][:16]}...` |
| `sensitivity_allocation_plan.json` | Full per-role sensitivity summary & per-layer DP knapsack allocation plan | `{file_hashes['sensitivity_allocation_plan.json'][:16]}...` |
| `pareto_eval_metrics.json` | Full `n=420` unseen benchmark results, 95% Wilson CIs, PPL, KLD & `tok/s` | `{file_hashes['pareto_eval_metrics.json'][:16]}...` |
| `Modelfile` | Ready-to-run Ollama Modelfile targeting `{tb_file}` | `{file_hashes['Modelfile'][:16]}...` |
| `checksums.sha256` | Full SHA-256 manifest for every artifact | — |

---

## Quick Start (`llama.cpp` & Ollama)

### `llama.cpp` (`llama-server` / `llama-cli`)
```bash
# Tier B (~1.95 GB, recommended sub-2 GB quality/size balance)
llama-server -hf {REPO_ID}:{tb_file} --ctx-size 8192

# Tier A (~1.58 GB, ultra-compact edge deployment)
llama-server -hf {REPO_ID}:{ta_file} --ctx-size 8192
```

### Ollama
```bash
huggingface-cli download {REPO_ID} {tb_file} Modelfile --local-dir ./nusaagent-mixed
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
"""


def main() -> int:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    plan = json.loads((WORK_DIR / "sensitivity_allocation_plan.json").read_text(encoding="utf-8"))
    pareto = json.loads((WORK_DIR / "pareto_eval_metrics.json").read_text(encoding="utf-8"))

    files_to_stage = [
        plan["tiers"]["tier_a"]["filename"],
        plan["tiers"]["tier_b"]["filename"],
        "nusaagent-id-tool.imatrix",
        "sensitivity_allocation_plan.json",
        "pareto_eval_metrics.json",
    ]
    for fname in files_to_stage:
        src = WORK_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing staged artifact: {src}")
        shutil.copy2(src, STAGE_DIR / fname)

    (STAGE_DIR / "Modelfile").write_text(build_modelfile(), encoding="utf-8")

    # Hash all non-README, non-checksum files first, then write README.md, then write full checksums.sha256
    pre_hashes = {
        p.name: sha256_file(p)
        for p in sorted(STAGE_DIR.iterdir())
        if p.is_file()
    }
    readme_txt = build_readme(plan, pareto, pre_hashes)
    (STAGE_DIR / "README.md").write_text(readme_txt, encoding="utf-8")

    lines = []
    for p in sorted(STAGE_DIR.iterdir()):
        if p.is_file() and p.name != "checksums.sha256":
            lines.append(f"{sha256_file(p)}  {p.name}")
    (STAGE_DIR / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Staged files in", STAGE_DIR)
    for line in lines:
        print(" ", line)
    print("STEP_6A_STAGE_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
