#!/usr/bin/env python3
"""Step 2-4: LookAtMyQuant-inspired per-tensor KL sensitivity measurement, knapsack bit-allocation, and GGUF build."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

# Prefer llama.cpp's bundled gguf-py (b13097) so all IQ2/IQ3/IQ4 dequantizers match the binary
LLAMA_CPP_DIR = Path("/content/llama.cpp")
if (LLAMA_CPP_DIR / "gguf-py").is_dir():
    sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))

from gguf import GGUFReader, dequantize  # noqa: E402

WORK_DIR = Path("/content/work_quant_nusa")
MERGED_DIR = WORK_DIR / "merged_bf16"
LLAMA_BIN_DIR = Path("/content/llama-bin/llama-b13097")

FULL_MENU: tuple[str, ...] = ("IQ2_XS", "Q2_K", "IQ3_XXS", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K")
HIGH_PRECISION_EXTRAS: tuple[str, ...] = ("Q8_0",)

TIER_CONFIGS: dict[str, dict[str, Any]] = {
    "tier_a": {
        "filename": "nusaagent-qwen3-4b-lamq-mixed-2_6bpw.gguf",
        "label": "LookAtMyQuant Mixed-Precision Tier A (~1.55 GB)",
        "target_file_bytes": 1_550_000_000,
    },
    "tier_b": {
        "filename": "nusaagent-qwen3-4b-lamq-mixed-3_2bpw.gguf",
        "label": "LookAtMyQuant Mixed-Precision Tier B (~1.95 GB)",
        "target_file_bytes": 1_950_000_000,
    },
}


def llama_env() -> dict[str, str]:
    sub = [str(p) for p in Path("/content/llama-bin").iterdir() if p.is_dir()]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(sub) + (f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else "")
    return env


def run_stream(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> tuple[int, str]:
    print("+ " + " ".join(cmd[:16]) + (" ..." if len(cmd) > 16 else ""), flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc, "".join(lines)


def unpermute(W: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Undo llama.cpp's RoPE Q/K row permutation back to Hugging Face layout."""
    rows, cols = W.shape
    return W.reshape(n_heads, rows // n_heads // 2, 2, cols).swapaxes(1, 2).reshape(rows, cols)


def build_gguf_map(model: Any, bf16_gguf: Path, cache_path: Path) -> dict[str, list[Any]]:
    """Map every 2D+ GGUF tensor to (hf_param_name, layout_transform, scale) by exact content matching."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))["map"]

    params = {n: p for n, p in model.named_parameters() if p.dim() >= 2}
    cfg = model.config
    heads = sorted({h for h in (getattr(cfg, "num_attention_heads", None), getattr(cfg, "num_key_value_heads", None)) if isinstance(h, int)})
    by_numel: dict[int, list[str]] = defaultdict(list)
    for n, p in params.items():
        by_numel[p.numel()].append(n)

    def layouts(A_: torch.Tensor, shape: torch.Size):
        yield "id", A_.reshape(shape)
        if A_.dim() == 2 and A_.T.shape == shape:
            yield "T", A_.T
        if A_.dim() == 2 and A_.shape == shape:
            for h in heads:
                if A_.shape[0] % (2 * h) == 0:
                    yield f"unpermute:{h}", unpermute(A_, h)

    mapping: dict[str, list[Any]] = {}
    used: set[str] = set()
    unmatched: list[str] = []
    reader = GGUFReader(str(bf16_gguf))
    for t in reader.tensors:
        if len(t.shape) < 2:
            continue
        arr = torch.from_numpy(dequantize(t.data, t.tensor_type).astype(np.float32))
        A_ = arr.reshape(int(t.shape[1]), int(t.shape[0]))
        found = None
        for n in by_numel.get(A_.numel(), []):
            if n in used:
                continue
            P = params[n].detach().float().cpu()
            for tr, X in layouts(A_, P.shape):
                x, y = X.reshape(-1)[:256], P.reshape(-1)[:256]
                denom = (x * x).sum().clamp(min=1e-30)
                c = float((x * y).sum() / denom)
                if not torch.allclose(c * x, y, rtol=1e-2, atol=1e-6):
                    continue
                c_full = float((X * P).sum() / (X * X).sum().clamp(min=1e-30))
                if float((c_full * X - P).abs().max()) <= 1e-2 * max(1e-6, float(P.abs().max())):
                    found = [n, tr, c_full]
                    break
            if found:
                break
        if found:
            mapping[t.name] = found
            used.add(found[0])
        else:
            unmatched.append(t.name)

    missing = sorted(n for n in params if n not in used)
    cache_path.write_text(
        json.dumps({"map": mapping, "unmatched_gguf": unmatched, "unmatched_hf": missing}, indent=2),
        encoding="utf-8",
    )
    print(f"[gguf_map] matched={len(mapping)} unmatched_gguf={unmatched} unmatched_hf={missing}", flush=True)
    return mapping


def parse_gguf_tensor_role(gguf_name: str) -> tuple[str, int | None]:
    if gguf_name == "token_embd.weight":
        return "token_embd", None
    if gguf_name == "output.weight":
        return "output", None
    m = re.match(r"^blk\.(\d+)\.([^.]+)\.weight$", gguf_name)
    if m:
        return m.group(2), int(m.group(1))
    return "other", None


def _dequant_single_tensor(
    gt_name: str,
    gt_type: Any,
    gt_type_name: str,
    gt_data: Any,
    gt_shape: tuple[int, ...],
    gt_n_bytes: int,
    mapping_entry: list[Any],
    target_shape: tuple[int, ...],
) -> tuple[str, str, int, torch.Tensor]:
    """Dequantize one GGUF tensor into a bfloat16 CPU tensor (thread-safe, zero fork)."""
    pname, tr, c = mapping_entry
    raw = torch.from_numpy(dequantize(gt_data, gt_type).astype(np.float32))
    X = raw.reshape(gt_shape[1], gt_shape[0]) if len(gt_shape) >= 2 else raw
    if tr == "T":
        X = X.T
    elif tr.startswith("unpermute:"):
        X = unpermute(X, int(tr.split(":")[1]))
    tens = (c * X).reshape(target_shape).to(torch.bfloat16).contiguous()
    return gt_name, gt_type_name, gt_n_bytes, tens


def prepare_candidates(bf16_gguf: Path, imat_path: Path, pure_dir: Path) -> dict[str, Any]:
    """Build pure candidate GGUFs for every menu type + naive uncalibrated Q2_K baseline."""
    pure_dir.mkdir(parents=True, exist_ok=True)
    qbin = str(LLAMA_BIN_DIR / "llama-quantize")
    env = llama_env()

    naive_path = WORK_DIR / "nusaagent-qwen3-4b-naive-q2_k.gguf"
    if not naive_path.is_file():
        print("[prepare] Building naive uncalibrated Q2_K baseline (no imatrix)...", flush=True)
        run_stream([qbin, str(bf16_gguf), str(naive_path), "Q2_K"], env=env)
    naive_reader = GGUFReader(str(naive_path))
    naive_types = dict(Counter(t.tensor_type.name for t in naive_reader.tensors))
    print(f"[naive Q2_K] size={naive_path.stat().st_size / 1e9:.4f} GB ({naive_path.stat().st_size} B)", flush=True)

    candidate_status: dict[str, Any] = {}
    for t in FULL_MENU + HIGH_PRECISION_EXTRAS:
        out_p = pure_dir / f"pure_{t}.gguf"
        if out_p.is_file():
            candidate_status[t] = {"path": str(out_p), "size_bytes": out_p.stat().st_size}
            continue
        cmd_strict = [
            qbin, "--imatrix", str(imat_path), "--pure",
            "--token-embedding-type", t, "--output-tensor-type", t,
            str(bf16_gguf), str(out_p), t,
        ]
        rc, _ = run_stream(cmd_strict, env=env, check=False)
        if rc != 0 or not out_p.is_file():
            if out_p.exists():
                out_p.unlink()
            cmd_fb = [
                qbin, "--imatrix", str(imat_path), "--pure",
                "--token-embedding-type", "Q4_K", "--output-tensor-type", "Q4_K",
                str(bf16_gguf), str(out_p), t,
            ]
            rc2, _ = run_stream(cmd_fb, env=env, check=False)
            if rc2 != 0 or not out_p.is_file():
                if out_p.exists():
                    out_p.unlink()
                continue
        candidate_status[t] = {"path": str(out_p), "size_bytes": out_p.stat().st_size}

    return {
        "naive_q2_k": {
            "path": str(naive_path),
            "size_bytes": naive_path.stat().st_size,
            "tensor_types": naive_types,
        },
        "candidates": candidate_status,
    }


def _should_measure_high_prec(gguf_name: str) -> bool:
    role, layer = parse_gguf_tensor_role(gguf_name)
    if role in ("token_embd", "output", "attn_v", "attn_output"):
        return True
    if layer is not None and layer in (0, 1, 2, 33, 34, 35):
        return True
    return False


def measure_per_tensor_kl(
    bf16_gguf: Path,
    pure_dir: Path,
    windows_path: Path,
    n_windows: int,
    records_path: Path,
) -> dict[str, Any]:
    """Measure per-tensor KL divergence against BF16 on held-out train-calibration windows."""
    print(f"[measure] Loading BF16 model and {n_windows}x512 held-out calibration windows...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MERGED_DIR, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mapping = build_gguf_map(model, bf16_gguf, WORK_DIR / "gguf_map.json")
    held = torch.load(windows_path, weights_only=True)[:n_windows].to("cuda")
    bs = 4
    with torch.inference_mode():
        ref_lp = [F.log_softmax(model(held[b : b + bs], use_cache=False).logits.float(), dim=-1) for b in range(0, len(held), bs)]

        def eval_kl() -> float:
            tot = 0.0
            n_tok = 0
            for b, lr in zip(range(0, len(held), bs), ref_lp):
                lp = F.log_softmax(model(held[b : b + bs], use_cache=False).logits.float(), dim=-1)
                tot += float((lr.exp() * (lr - lp)).sum().item())
                n_tok += lp.shape[0] * lp.shape[1]
            return tot / n_tok

        kl_floor = eval_kl()
        print(f"[measure] KL floor (nothing quantized) = {kl_floor:.6e}", flush=True)

        params = dict(model.named_parameters())
        shapes = {n: tuple(p.shape) for n, p in params.items()}

        if records_path.is_file():
            data = json.loads(records_path.read_text(encoding="utf-8"))
            seen_pairs = {(r["gguf_tensor"], r["option"]) for r in data["records"]}
            recs: list[dict[str, Any]] = list(data["records"])
            print(f"[measure] Resumed {len(recs)} existing tensor-option records.", flush=True)
        else:
            seen_pairs = set()
            recs = []

        # BF16 reference (0 dKL)
        bf16_reader = GGUFReader(str(bf16_gguf))
        for gt in bf16_reader.tensors:
            if gt.name not in mapping:
                continue
            key = (gt.name, "BF16")
            if key in seen_pairs:
                continue
            pname, _, _ = mapping[gt.name]
            role, layer = parse_gguf_tensor_role(gt.name)
            n_el = int(params[pname].numel())
            recs.append(
                {
                    "gguf_tensor": gt.name,
                    "hf_param": pname,
                    "role": role,
                    "layer": layer,
                    "option": "BF16",
                    "stored_type": gt.tensor_type.name,
                    "n_elements": n_el,
                    "n_bytes": int(gt.n_bytes),
                    "bpw": round(8.0 * int(gt.n_bytes) / n_el, 4),
                    "dkl": 0.0,
                }
            )
            seen_pairs.add(key)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            for t in FULL_MENU + HIGH_PRECISION_EXTRAS:
                pfile = pure_dir / f"pure_{t}.gguf"
                if not pfile.is_file():
                    continue
                reader = GGUFReader(str(pfile))
                todo_tensors = [
                    gt
                    for gt in reader.tensors
                    if gt.name in mapping
                    and (gt.name, gt.tensor_type.name) not in seen_pairs
                    and (t in FULL_MENU or _should_measure_high_prec(gt.name))
                ]
                if not todo_tensors:
                    print(f"[measure] {t}: already complete.", flush=True)
                    continue

                t0 = time.time()
                n_hit = 0

                def _submit(gt_obj: Any):
                    pname = mapping[gt_obj.name][0]
                    return prefetch_pool.submit(
                        _dequant_single_tensor,
                        gt_obj.name,
                        gt_obj.tensor_type,
                        gt_obj.tensor_type.name,
                        gt_obj.data,
                        tuple(int(x) for x in gt_obj.shape),
                        int(gt_obj.n_bytes),
                        mapping[gt_obj.name],
                        shapes[pname],
                    )

                fut = _submit(todo_tensors[0])
                for idx in range(len(todo_tensors)):
                    gname, actual_opt, n_bytes, tens_bf16 = fut.result()
                    if idx + 1 < len(todo_tensors):
                        fut = _submit(todo_tensors[idx + 1])

                    if (gname, actual_opt) in seen_pairs:
                        continue
                    pname, _, _ = mapping[gname]
                    P_ = params[pname]
                    orig = P_.data.clone()
                    P_.data.copy_(tens_bf16, non_blocking=False)
                    dkl = max(0.0, eval_kl() - kl_floor)
                    P_.data.copy_(orig)

                    role, layer = parse_gguf_tensor_role(gname)
                    n_el = int(P_.numel())
                    recs.append(
                        {
                            "gguf_tensor": gname,
                            "hf_param": pname,
                            "role": role,
                            "layer": layer,
                            "option": actual_opt,
                            "stored_type": actual_opt,
                            "n_elements": n_el,
                            "n_bytes": n_bytes,
                            "bpw": round(8.0 * n_bytes / n_el, 4),
                            "dkl": dkl,
                        }
                    )
                    seen_pairs.add((gname, actual_opt))
                    n_hit += 1
                    if n_hit % 32 == 0 or n_hit == len(todo_tensors):
                        print(
                            f"[measure] {t}: {n_hit}/{len(todo_tensors)} elapsed={time.time() - t0:.1f}s (last={gname} dkl={dkl:.3e})",
                            flush=True,
                        )

                out_obj = {
                    "kl_floor": kl_floor,
                    "windows": [int(held.shape[0]), int(held.shape[1])],
                    "records": recs,
                }
                records_path.write_text(json.dumps(out_obj, indent=1), encoding="utf-8")
                print(f"[measure] {t}: checkpointed {n_hit} tensors in {time.time() - t0:.1f}s (total={len(recs)})", flush=True)

    del model
    torch.cuda.empty_cache()
    return json.loads(records_path.read_text(encoding="utf-8"))


def solve_knapsack(groups: list[list[tuple[int, float]]], budget_bytes: int, cells: int = 100_000) -> list[int]:
    """Exact LookAtMyQuant DP knapsack (compiler.py): min sum(dkl) s.t. sum(bytes) <= budget_bytes."""
    lo = [min(c for c, _ in g) for g in groups]
    room = budget_bytes - sum(lo)
    if room < 0:
        raise RuntimeError(f"Budget {budget_bytes} is {-room} bytes below minimum achievable {sum(lo)}")
    unit = room / cells if room > 0 else 1.0
    steps = [[int(math.ceil((c - m) / unit - 1e-9)) for c, _ in g] for g, m in zip(groups, lo)]

    dp = np.zeros(cells + 1, dtype=np.float64)
    pick = np.zeros((len(groups), cells + 1), dtype=np.int16)
    for i, g in enumerate(groups):
        new = np.full(cells + 1, np.inf, dtype=np.float64)
        arg = np.zeros(cells + 1, dtype=np.int16)
        for o, ((_, loss), w) in enumerate(zip(g, steps[i])):
            if w > cells:
                continue
            cand = np.full(cells + 1, np.inf, dtype=np.float64)
            cand[w:] = dp[: cells + 1 - w] + loss
            better = cand < new
            new[better] = cand[better]
            arg[better] = o
        dp = new
        pick[i] = arg

    c = cells
    choice: list[int] = []
    for i in range(len(groups) - 1, -1, -1):
        o = int(pick[i, c])
        choice.append(o)
        c -= steps[i][o]
    return choice[::-1]


def build_and_verify_tier(
    tier_key: str,
    tier_cfg: dict[str, Any],
    tensor_names: list[str],
    by_tensor: dict[str, list[dict[str, Any]]],
    overhead_bytes: int,
    bf16_gguf: Path,
    imat_path: Path,
) -> dict[str, Any]:
    """Solve knapsack for a tier, run llama-quantize with --tensor-type overrides, and verify every tensor."""
    target_file_bytes = int(tier_cfg["target_file_bytes"])
    tensor_budget = target_file_bytes - overhead_bytes

    groups = [[(r["n_bytes"], r["dkl"]) for r in by_tensor[n]] for n in tensor_names]
    picks = solve_knapsack(groups, tensor_budget, cells=100_000)

    chosen: dict[str, dict[str, Any]] = {}
    overrides: list[str] = []
    want: dict[str, str] = {}
    emb_type = None
    out_type = None

    for name, idx in zip(tensor_names, picks):
        rec = by_tensor[name][idx]
        chosen[name] = rec
        tname = rec["option"].upper()
        want[name] = tname
        if name == "token_embd.weight":
            emb_type = tname
        elif name == "output.weight":
            out_type = tname
        else:
            overrides += ["--tensor-type", f"^{re.escape(name)}$={tname.lower()}"]

    out_path = WORK_DIR / tier_cfg["filename"]
    cmd = [str(LLAMA_BIN_DIR / "llama-quantize"), "--imatrix", str(imat_path)]
    if emb_type:
        cmd += ["--token-embedding-type", emb_type]
    if out_type:
        cmd += ["--output-tensor-type", out_type]
    cmd += overrides + [str(bf16_gguf), str(out_path), "Q4_K"]

    if out_path.is_file():
        out_path.unlink()
    run_stream(cmd, env=llama_env())

    actual_reader = GGUFReader(str(out_path))
    got = {t.name: t.tensor_type.name for t in actual_reader.tensors}
    mismatches = {n: {"planned": want[n], "actual": got.get(n)} for n in want if got.get(n) != want[n]}

    actual_bytes = out_path.stat().st_size
    total_weights = sum(chosen[n]["n_elements"] for n in tensor_names)
    decoder_weights = sum(chosen[n]["n_elements"] for n in tensor_names if n not in ("token_embd.weight", "output.weight"))
    total_tensor_bytes = sum(int(t.n_bytes) for t in actual_reader.tensors if t.name in want)
    decoder_tensor_bytes = sum(int(t.n_bytes) for t in actual_reader.tensors if t.name in want and t.name not in ("token_embd.weight", "output.weight"))

    type_hist = dict(Counter(want.values()))
    by_role_bpw: dict[str, float] = {}
    role_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for n, r in chosen.items():
        role_groups[r["role"]].append(r)
    for role, rlist in sorted(role_groups.items()):
        w_sum = sum(x["n_elements"] for x in rlist)
        b_sum = sum(x["n_bytes"] for x in rlist)
        by_role_bpw[role] = round(8.0 * b_sum / w_sum, 3)

    by_layer: dict[str, dict[str, str]] = defaultdict(dict)
    for n, r in chosen.items():
        if r["layer"] is not None:
            by_layer[f"blk.{r['layer']}"][r["role"]] = r["option"]

    result = {
        "filename": tier_cfg["filename"],
        "label": tier_cfg["label"],
        "target_file_bytes": target_file_bytes,
        "actual_file_bytes": actual_bytes,
        "actual_size_gb": round(actual_bytes / 1e9, 4),
        "actual_size_gib": round(actual_bytes / (1024**3), 4),
        "avg_weight_bpw": round(8.0 * total_tensor_bytes / total_weights, 3),
        "avg_decoder_bpw": round(8.0 * decoder_tensor_bytes / decoder_weights, 3),
        "effective_file_bpw_vs_4b": round(8.0 * actual_bytes / total_weights, 3),
        "predicted_total_dkl": round(sum(r["dkl"] for r in chosen.values()), 6),
        "tensor_type_histogram": type_hist,
        "mean_bpw_by_role": by_role_bpw,
        "token_embd_type": want.get("token_embd.weight"),
        "planned_tensor_count": len(want),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "per_layer_allocation": dict(sorted(by_layer.items(), key=lambda kv: int(kv[0].split(".")[1]))),
    }
    print(
        f"[{tier_key}] built {out_path.name}: {result['actual_size_gb']:.3f} GB ({result['actual_size_gib']:.3f} GiB) | "
        f"weight_bpw={result['avg_weight_bpw']} | decoder_bpw={result['avg_decoder_bpw']} | "
        f"pred_dkl={result['predicted_total_dkl']:.4f} | mismatches={len(mismatches)} | hist={type_hist}",
        flush=True,
    )
    return result


def summarize_sensitivity_by_role(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_role_opt: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        if r["option"] == "BF16":
            continue
        by_role_opt[(r["role"], r["option"])].append(r["dkl"])
    summary: dict[str, dict[str, float]] = defaultdict(dict)
    for (role, opt), vals in sorted(by_role_opt.items()):
        summary[role][opt] = round(statistics.mean(vals), 6)
    return dict(summary)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=4, help="Number of 512-token held-out train windows for sensitivity KL.")
    ap.add_argument("--tier-a-bytes", type=int, default=1_550_000_000, help="Tier A target bytes (~1.55 GB).")
    ap.add_argument("--tier-b-bytes", type=int, default=1_950_000_000, help="Tier B target bytes (~1.95 GB).")
    args = ap.parse_args()

    bf16_gguf = WORK_DIR / "bf16.gguf"
    imat_path = WORK_DIR / "nusaagent-id-tool.imatrix"
    windows_path = WORK_DIR / "sens_heldout_windows.pt"
    pure_dir = WORK_DIR / "pure_candidates"
    records_path = WORK_DIR / "sensitivity_records.json"

    prep_info = prepare_candidates(bf16_gguf, imat_path, pure_dir)
    sens_data = measure_per_tensor_kl(bf16_gguf, pure_dir, windows_path, args.windows, records_path)

    by_tensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sens_data["records"]:
        by_tensor[r["gguf_tensor"]].append(r)
    for n in by_tensor:
        by_tensor[n].sort(key=lambda x: (x["n_bytes"], x["dkl"]))

    tensor_names = sorted(by_tensor)
    bf16_reader = GGUFReader(str(bf16_gguf))
    mapped_bf16_bytes = sum(int(t.n_bytes) for t in bf16_reader.tensors if t.name in by_tensor)
    overhead_bytes = bf16_gguf.stat().st_size - mapped_bf16_bytes
    print(f"[allocate] mapped_tensors={len(tensor_names)} overhead_bytes={overhead_bytes / 1e6:.2f} MB", flush=True)

    TIER_CONFIGS["tier_a"]["target_file_bytes"] = args.tier_a_bytes
    TIER_CONFIGS["tier_b"]["target_file_bytes"] = args.tier_b_bytes
    naive_bytes = int(prep_info["naive_q2_k"]["size_bytes"])

    tier_results: dict[str, Any] = {}
    for tk, tcfg in TIER_CONFIGS.items():
        tier_results[tk] = build_and_verify_tier(
            tk,
            tcfg,
            tensor_names,
            by_tensor,
            overhead_bytes,
            bf16_gguf,
            imat_path,
        )

    plan_doc = {
        "methodology": "LookAtMyQuant sensitivity-guided mixed-precision allocation (per-tensor KL divergence on held-out train-only Indonesian tool/RAG windows + DP knapsack over GGUF tensor byte budgets)",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "lora_adapter": "ridloabelian/nusaagent-qwen3-4b-lora",
        "imatrix_file": "nusaagent-id-tool.imatrix",
        "calibration_zero_leakage": json.loads((WORK_DIR / "leakage_audit.json").read_text(encoding="utf-8")),
        "sensitivity_measurement": {
            "kl_floor_bf16": sens_data["kl_floor"],
            "heldout_train_windows": sens_data["windows"],
            "menu_candidates": sorted(prep_info["candidates"].keys()),
            "total_quantized_tensors": len(tensor_names),
            "overhead_bytes_metadata_and_norms": overhead_bytes,
            "mean_dkl_by_role_and_type": summarize_sensitivity_by_role(sens_data["records"]),
        },
        "ablation_naive_q2_k": {
            "filename": "nusaagent-qwen3-4b-naive-q2_k.gguf",
            "imatrix_used": False,
            "actual_file_bytes": naive_bytes,
            "actual_size_gb": round(naive_bytes / 1e9, 4),
            "actual_size_gib": round(naive_bytes / (1024**3), 4),
            "tensor_type_histogram": prep_info["naive_q2_k"]["tensor_types"],
        },
        "tiers": tier_results,
    }
    (WORK_DIR / "sensitivity_allocation_plan.json").write_text(
        json.dumps(plan_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("STEP_2_AND_3_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
