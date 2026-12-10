#!/usr/bin/env python3
"""Step 1: Merge NusaAgent-4B BF16 weights, convert to BF16 GGUF, audit zero-leakage train calibration, and compute imatrix."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from gguf import GGUFReader
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
LORA_REPO_ID = "ridloabelian/nusaagent-qwen3-4b-lora"
DATASET_ID = "ridloabelian/nusatool-bench"
SEED = 20261210

WORK_DIR = Path("/content/work_quant_nusa")
MERGED_DIR = WORK_DIR / "merged_bf16"
LLAMA_CPP_DIR = Path("/content/llama.cpp")
LLAMA_BIN_DIR = Path("/content/llama-bin/llama-b13097")


def llama_env() -> dict[str, str]:
    sub = [str(p) for p in Path("/content/llama-bin").iterdir() if p.is_dir()]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(sub) + (f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else "")
    return env


def run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:], flush=True)
        print(proc.stderr[-3000:], file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc.stdout + proc.stderr


def _as_obj(val: Any) -> Any:
    return json.loads(val) if isinstance(val, str) else val


def stratified_split(rows: list[dict[str, Any]], holdout_n: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split train rows into (imatrix_rows, sens_heldout_rows) stratified by behavior & primary_tool."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(r["expected_behavior"], r["primary_tool"])].append(r)

    for key in sorted(buckets):
        rng.shuffle(buckets[key])

    total = len(rows)
    holdout: list[dict[str, Any]] = []
    train_cal: list[dict[str, Any]] = []

    # Proportional allocation per bucket
    remainders: list[tuple[float, tuple[str, str]]] = []
    allocated: dict[tuple[str, str], int] = {}
    for key, items in sorted(buckets.items()):
        exact = len(items) * holdout_n / total
        k = int(exact)
        allocated[key] = k
        remainders.append((exact - k, key))

    deficit = holdout_n - sum(allocated.values())
    remainders.sort(reverse=True)
    for _, key in remainders[:deficit]:
        allocated[key] += 1

    for key in sorted(buckets):
        items = buckets[key]
        k = allocated[key]
        holdout.extend(items[:k])
        train_cal.extend(items[k:])

    # Round-robin interleave across (expected_behavior, primary_tool) so truncated chunk passes see balanced coverage
    def interleave_stratified(items: list[dict[str, Any]], s: int) -> list[dict[str, Any]]:
        r_local = random.Random(s)
        by_bt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_bt[(it["expected_behavior"], it["primary_tool"])].append(it)
        keys = sorted(by_bt)
        r_local.shuffle(keys)
        for k in keys:
            r_local.shuffle(by_bt[k])
        out: list[dict[str, Any]] = []
        idx = 0
        while len(out) < len(items):
            progressed = False
            for k in keys:
                if idx < len(by_bt[k]):
                    out.append(by_bt[k][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return out

    return interleave_stratified(train_cal, seed + 1), interleave_stratified(holdout, seed + 2)


def render_trajectory(row: dict[str, Any], tokenizer: Any) -> str:
    msgs = _as_obj(row["messages"])
    tools = _as_obj(row["tools"])
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
        )


def audit_zero_leakage(ds: Any) -> dict[str, Any]:
    train_rows = list(ds["train"])
    eval_splits = ["validation", "test_casual_code_switch_tools", "test_multi_step_rag_grounded", "test_abstention_and_injection_defense"]
    eval_rows = [r for sp in eval_splits for r in ds[sp]]

    for r in train_rows:
        assert r["split"] == "train", f"Unexpected split in train: {r['split']}"
        assert str(r["id"]).startswith("nusaagent_train_"), f"Unexpected ID in train: {r['id']}"

    train_ids = {r["id"] for r in train_rows}
    eval_ids = {r["id"] for r in eval_rows}
    train_qs = {r["query_signature"] for r in train_rows}
    eval_qs = {r["query_signature"] for r in eval_rows}
    train_docs = {d for r in train_rows for d in (r.get("doc_ids") or [])}
    eval_docs = {d for r in eval_rows for d in (r.get("doc_ids") or [])}
    train_ents = {e for r in train_rows for e in (r.get("entity_keys") or [])}
    eval_ents = {e for r in eval_rows for e in (r.get("entity_keys") or [])}

    audit = {
        "dataset_id": DATASET_ID,
        "train_count": len(train_rows),
        "validation_count": len(ds["validation"]),
        "test_total_count": sum(len(ds[sp]) for sp in eval_splits if sp.startswith("test_")),
        "id_overlap": len(train_ids & eval_ids),
        "query_signature_overlap": len(train_qs & eval_qs),
        "doc_id_overlap": len(train_docs & eval_docs),
        "entity_key_overlap": len(train_ents & eval_ents),
        "train_behavior_counts": dict(Counter(r["expected_behavior"] for r in train_rows)),
        "train_tool_counts": dict(Counter(r["primary_tool"] for r in train_rows)),
    }
    for k in ("id_overlap", "query_signature_overlap", "doc_id_overlap", "entity_key_overlap"):
        if audit[k] != 0:
            raise RuntimeError(f"Zero-leakage assertion failed on {k}={audit[k]}")
    return audit


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Merge base + LoRA in BF16
    if not (MERGED_DIR / "config.json").is_file():
        print("[1/5] Merging Qwen/Qwen3-4B-Instruct-2507 + ridloabelian/nusaagent-qwen3-4b-lora in BF16...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
        )
        peft_model = PeftModel.from_pretrained(base, LORA_REPO_ID)
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(MERGED_DIR, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(LORA_REPO_ID, use_fast=True)
        tokenizer.save_pretrained(MERGED_DIR)
        del merged, peft_model, base
    else:
        print("[1/5] Reusing existing merged BF16 directory.", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MERGED_DIR, use_fast=True)

    # 2. Convert merged BF16 HF -> BF16 GGUF
    bf16_gguf = WORK_DIR / "bf16.gguf"
    if not bf16_gguf.is_file():
        print("[2/5] Converting merged BF16 model to GGUF...", flush=True)
        run(
            [
                sys.executable,
                str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"),
                str(MERGED_DIR),
                "--outtype",
                "bf16",
                "--outfile",
                str(bf16_gguf),
            ]
        )
    else:
        print("[2/5] Reusing existing bf16.gguf.", flush=True)

    reader = GGUFReader(str(bf16_gguf))
    arch = str(bytes(reader.fields["general.architecture"].parts[-1]), "utf-8")
    tensors_info = [
        {
            "name": t.name,
            "type": t.tensor_type.name,
            "shape": [int(x) for x in t.shape],
            "n_elements": int(t.n_elements),
            "n_bytes": int(t.n_bytes),
        }
        for t in reader.tensors
    ]
    (WORK_DIR / "bf16_tensors.json").write_text(
        json.dumps({"arch": arch, "tensor_count": len(tensors_info), "file_bytes": bf16_gguf.stat().st_size, "tensors": tensors_info}, indent=2),
        encoding="utf-8",
    )
    print(f"[bf16.gguf] arch={arch} tensors={len(tensors_info)} size_gb={bf16_gguf.stat().st_size / 1e9:.3f}", flush=True)

    # 3. Zero-leakage train-only calibration & sensitivity held-out corpus
    print("[3/5] Loading ridloabelian/nusatool-bench and auditing zero leakage...", flush=True)
    ds = load_dataset(DATASET_ID)
    leak_audit = audit_zero_leakage(ds)

    train_rows = list(ds["train"])
    imatrix_rows, sens_rows = stratified_split(train_rows, holdout_n=300, seed=SEED)

    # Render calibration corpus (1500 train rows -> calib_imatrix.txt)
    imat_texts = [render_trajectory(r, tokenizer) for r in imatrix_rows]
    calib_txt_path = WORK_DIR / "calib_imatrix.txt"
    calib_txt_path.write_text("\n\n".join(imat_texts), encoding="utf-8")

    # Render sensitivity held-out corpus (300 disjoint train rows ONLY -> never in imatrix, never val/test)
    sens_texts = [render_trajectory(r, tokenizer) for r in sens_rows]
    sens_txt_path = WORK_DIR / "calib_sens_heldout.txt"
    sens_txt_path.write_text("\n\n".join(sens_texts), encoding="utf-8")
    (WORK_DIR / "calib_sens_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sens_rows) + "\n",
        encoding="utf-8",
    )

    # Pack 16 fixed 512-token windows from sens_rows for exact KL sensitivity measurement
    all_sens_ids: list[int] = []
    for txt in sens_texts:
        all_sens_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
    win_len = 512
    n_wins = min(16, len(all_sens_ids) // win_len)
    windows = torch.tensor(
        [all_sens_ids[i * win_len : (i + 1) * win_len] for i in range(n_wins)],
        dtype=torch.long,
    )
    torch.save(windows, WORK_DIR / "sens_heldout_windows.pt")

    # Also render unseen test splits (420 rows) purely for Step 5 perplexity/KLD eval
    test_splits = ("test_casual_code_switch_tools", "test_multi_step_rag_grounded", "test_abstention_and_injection_defense")
    test_rows = [r for sp in test_splits for r in ds[sp]]
    test_texts = [render_trajectory(r, tokenizer) for r in test_rows]
    (WORK_DIR / "test_unseen_ppl.txt").write_text("\n\n".join(test_texts), encoding="utf-8")

    exposed_tools = {
        t["function"]["name"]
        for r in imatrix_rows
        for t in _as_obj(r["tools"])
    }
    leak_audit.update(
        {
            "imatrix_train_rows": len(imatrix_rows),
            "imatrix_behavior_counts": dict(Counter(r["expected_behavior"] for r in imatrix_rows)),
            "imatrix_primary_tool_count": len({r["primary_tool"] for r in imatrix_rows}),
            "imatrix_exposed_tool_schema_count": len(exposed_tools),
            "imatrix_id_sample": [r["id"] for r in imatrix_rows[:5]],
            "sens_heldout_train_rows": len(sens_rows),
            "sens_heldout_behavior_counts": dict(Counter(r["expected_behavior"] for r in sens_rows)),
            "sens_heldout_windows_shape": list(windows.shape),
            "imatrix_vs_sens_overlap": len({r["id"] for r in imatrix_rows} & {r["id"] for r in sens_rows}),
            "test_eval_rows": len(test_rows),
        }
    )
    assert leak_audit["imatrix_vs_sens_overlap"] == 0
    assert leak_audit["imatrix_primary_tool_count"] == 15
    assert leak_audit["imatrix_exposed_tool_schema_count"] == 18
    (WORK_DIR / "leakage_audit.json").write_text(json.dumps(leak_audit, indent=2), encoding="utf-8")
    print(f"[audit] Zero leakage verified! imatrix_rows={len(imatrix_rows)}, sens_heldout={len(sens_rows)}, windows={tuple(windows.shape)}", flush=True)

    # 4. Compute nusaagent-id-tool.imatrix with llama-imatrix on GPU
    imat_path = WORK_DIR / "nusaagent-id-tool.imatrix"
    if not imat_path.is_file():
        print("[4/5] Computing nusaagent-id-tool.imatrix via llama-imatrix (CUDA)...", flush=True)
        imat_log = run(
            [
                str(LLAMA_BIN_DIR / "llama-imatrix"),
                "-m",
                str(bf16_gguf),
                "-f",
                str(calib_txt_path),
                "-o",
                str(imat_path),
                "-c",
                "512",
                "--chunks",
                "256",
                "--parse-special",
                "--process-output",
                "-ngl",
                "999",
            ],
            env=llama_env(),
        )
        (WORK_DIR / "imatrix_run.log").write_text(imat_log[-10000:], encoding="utf-8")
    else:
        print("[4/5] Reusing existing nusaagent-id-tool.imatrix.", flush=True)

    # Verify imatrix statistics
    stats_out = run(
        [str(LLAMA_BIN_DIR / "llama-imatrix"), "-m", str(bf16_gguf), "--in-file", str(imat_path), "--show-statistics"],
        env=llama_env(),
    )
    (WORK_DIR / "imatrix_stats.txt").write_text(stats_out, encoding="utf-8")
    print(f"[imatrix] size_mb={imat_path.stat().st_size / 1e6:.2f} | stats lines={len(stats_out.splitlines())}", flush=True)

    # 5. Benchmark single BF16 KL forward pass speed on GPU
    print("[5/5] Timing BF16 KL reference pass on GPU...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MERGED_DIR, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    win_gpu = windows.to("cuda")
    t_fw = time.time()
    with torch.no_grad():
        for b in range(0, len(win_gpu), 4):
            _ = torch.nn.functional.log_softmax(model(win_gpu[b : b + 4], use_cache=False).logits.float(), dim=-1)
    torch.cuda.synchronize()
    dt16 = time.time() - t_fw
    print(f"[timing] 16x512 BF16 forward+log_softmax took {dt16:.3f}s (8x512 est ~{dt16/2:.3f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"STEP_1_COMPLETE in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
