#!/usr/bin/env python3
"""Quick 3-item smoke check on Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB (stock vs fast, off vs low, warm vs cold fadvise)."""

import json
import os
import time
from pathlib import Path

import torch
from runtime_cuda import eos_ids, open_model, stream_tokens


def read_proc_io() -> dict[str, int]:
    return {
        k.strip(): int(v.strip())
        for k, v in (l.split(":", 1) for l in Path("/proc/self/io").read_text().splitlines())
    }


def evict_model_flash_files(model_dir: Path) -> int:
    count = 0
    for p in list(model_dir.glob("layer_*_cold.bin")) + [model_dir / "ple_ngram.bin", model_dir / "ple_ngram_index.bin"]:
        if p.is_file():
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                count += 1
            finally:
                os.close(fd)
    return count


def render_qwen4_prompt(tokenizer, messages, tools, effort="off"):
    kw = {"tokenize": True, "add_generation_prompt": True, "reasoning_effort": effort}
    if tools:
        kw["tools"] = tools
    res = tokenizer.apply_chat_template(messages, **kw)
    if hasattr(res, "input_ids"):
        return list(res.input_ids)
    if isinstance(res, dict):
        return list(res["input_ids"])
    return list(res)


def main():
    items = [json.loads(l) for l in Path("/content/eval_suite_n120.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_tc = next(x for x in items if x["category"] == "nusatool_casual_idr")
    sample_nv = next(x for x in items if x["category"] == "nusaverif_rag_verif")
    sample_math = next(x for x in items if x["category"] == "paired_reasoning_id")

    repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
    for rmode in ["stock", "fast"]:
        t_load = time.perf_counter()
        with open_model(repo, device="cuda", router_mode=rmode) as (model, tok):
            print(f"\n=== Loaded {repo} router_mode={rmode} in {time.perf_counter()-t_load:.2f}s | path={model.path} ===", flush=True)
            eos = eos_ids(model, tok)
            print("eos_ids:", eos, "active_router_mode:", model.target.active_router_mode, flush=True)
            # Check cold_store and ple_reader fds
            if model.target.cold_store is not None:
                print("cold_store fds:", len(model.target.cold_store._fds), "cache_bytes:", model.target.cold_store.max_cache_bytes, flush=True)

            for effort in (["off", "low"] if rmode == "stock" else ["off"]):
                for label, item in [("tool", sample_tc), ("verif", sample_nv), ("math", sample_math)]:
                    msgs = json.loads(item["messages_json"])
                    tools = json.loads(item["tools_json"])
                    ids = render_qwen4_prompt(tok, msgs, tools, effort=effort)
                    max_tok = 256 if effort == "off" else 512

                    # Warm run
                    io0 = read_proc_io()
                    stats = {}
                    out_ids = list(stream_tokens(model, ids, max_tokens=max_tok, eos_ids=eos, temperature=0.0, stats_out=stats))
                    io1 = read_proc_io()
                    txt = tok.decode(out_ids, skip_special_tokens=False)
                    n_gen = max(1, len(out_ids))
                    print(
                        f"[{rmode}][{effort}][WARM][{label}] in={len(ids)} out={len(out_ids)} "
                        f"ttft={stats.get('time_to_first_token_seconds', 0):.3f}s "
                        f"tps={stats.get('decode_tokens_per_second') or 0:.2f} "
                        f"rchar/tok={(io1['rchar']-io0['rchar'])/n_gen/1e6:.2f}MB "
                        f"read_bytes/tok={(io1['read_bytes']-io0['read_bytes'])/n_gen/1e6:.2f}MB",
                        flush=True,
                    )
                    print("  RAW:", repr(txt[:320]), flush=True)

                    if effort == "off" and label == "math":
                        # Cold eviction test on same prompt
                        if model.target.cold_store is not None:
                            model.target.cold_store._cache.clear()
                            model.target.cold_store.cur_bytes = 0
                        ev = evict_model_flash_files(model.path)
                        io2 = read_proc_io()
                        stats_c = {}
                        out_c = list(stream_tokens(model, ids, max_tokens=128, eos_ids=eos, temperature=0.0, stats_out=stats_c))
                        io3 = read_proc_io()
                        n_c = max(1, len(out_c))
                        print(
                            f"[{rmode}][{effort}][COLD evicted={ev}][{label}] out={len(out_c)} "
                            f"ttft={stats_c.get('time_to_first_token_seconds', 0):.3f}s "
                            f"tps={stats_c.get('decode_tokens_per_second') or 0:.2f} "
                            f"rchar/tok={(io3['rchar']-io2['rchar'])/n_c/1e6:.2f}MB "
                            f"read_bytes/tok={(io3['read_bytes']-io2['read_bytes'])/n_c/1e6:.2f}MB",
                            flush=True,
                        )
            print("Peak CUDA VRAM GB:", torch.cuda.max_memory_allocated() / (1024**3), flush=True)
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
