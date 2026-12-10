#!/usr/bin/env python3
"""End-to-end verification suite for Local LLM & Flash-Offload Reality Checker."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
Z_95 = 1.959963984540054


def wilson_ci(acc_prob: float, n: int, z: float = Z_95) -> tuple[float, float]:
    p = min(1.0, max(0.0, float(acc_prob)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def verify_files_exist() -> None:
    required = [
        "index.html",
        "styles.css",
        "app.js",
        "README.md",
        "verify_space.py",
        "data/empirical_audit.json",
    ]
    missing = [rel for rel in required if not (HERE / rel).is_file()]
    assert not missing, f"Missing required Space files: {missing}"


def verify_readme_and_html() -> None:
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n"), "README.md must start with YAML frontmatter"
    assert "sdk: static" in readme, "README.md missing sdk: static"
    assert "app_file: index.html" in readme, "README.md missing app_file: index.html"
    assert "license: apache-2.0" in readme, "README.md missing license: apache-2.0"
    m_desc = re.search(r"^short_description:\s*(.+)$", readme, re.MULTILINE)
    assert m_desc and len(m_desc.group(1).strip()) <= 60, "short_description must be <= 60 chars"

    html = (HERE / "index.html").read_text(encoding="utf-8")
    for expected in [
        "./styles.css",
        "./app.js",
        "https://huggingface.co/spaces/ridloabelian/sovereign-local-llm-auditor",
        "https://huggingface.co/spaces/ridloabelian/nusastack-playground",
        "https://huggingface.co/datasets/ridloabelian/extreme-quant-reality-bench",
        "https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf",
        "2K",
        "8K",
        "32K",
        "128K",
        "256K",
        "1M",
    ]:
        assert expected in html, f"index.html missing expected string/link: {expected}"

    # Ensure no sensitive local paths or raw tokens leaked into Space assets
    forbidden_patterns = [r"/root/vault", r"secrets\.env", r"hf_[A-Za-z0-9]{15,}"]
    for rel in ["index.html", "styles.css", "app.js", "README.md", "data/empirical_audit.json"]:
        txt = (HERE / rel).read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not re.search(pat, txt), f"Forbidden pattern {pat!r} found in {rel}"


def verify_empirical_json() -> dict:
    data = json.loads((HERE / "data/empirical_audit.json").read_text(encoding="utf-8"))
    assert data.get("schema_version") == "2.0.0"
    assert data.get("audit_status") == "v2_live_empirical"
    models = data.get("models", [])
    assert len(models) == 6, f"Expected 6 audited presets in empirical_audit.json, got {len(models)}"

    expected_repos = {
        "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
        "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB",
        "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB",
        "ridloabelian/nusaagent-qwen3-4b-gguf",
        "ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf",
    }
    by_repo = {m["repo_id"]: m for m in models}
    assert set(by_repo) == expected_repos, f"Preset mismatch: {set(by_repo) ^ expected_repos}"

    for m in models:
        assert m["ram_weights_gb"] > 0
        assert m["total_disk_gb"] >= m["ram_weights_gb"]
        assert "embed_gb" in m, f"Missing embed_gb on {m['repo_id']}"
        for claim in m.get("benchmark_claims", []):
            lo, hi = wilson_ci(claim["accuracy"], int(claim["n"]))
            stored_lo, stored_hi = claim["wilson_95_ci"]
            assert abs(lo - stored_lo) < 5e-4, f"{m['repo_id']} {claim['suite']} lo mismatch: {lo:.4f} vs {stored_lo}"
            assert abs(hi - stored_hi) < 5e-4, f"{m['repo_id']} {claim['suite']} hi mismatch: {hi:.4f} vs {stored_hi}"

    # Verify #10 notes: embed_gb flash sum on 3.5-10.6GB + Inkling macro-4 note
    q35 = by_repo["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"]
    flash_parts = q35["cold_experts_gb"] + q35["ple_gb"] + q35["embed_gb"]
    assert abs(flash_parts - q35["flash_cold_gb"]) < 5e-4, f"Flash parts {flash_parts} != {q35['flash_cold_gb']}"
    ink = by_repo["shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"]
    assert "macro-4" in ink["benchmark_claims"][0]["suite"].lower()
    assert abs(ink["benchmark_claims"][0]["binomial_equiv_accuracy"] - 600 / 762) < 5e-4

    # Cross-check against sibling empirical JSONs when running in the local repo tree
    bench_sum_path = HERE.parent / "bench_qwen4" / "summary_metrics.json"
    bench_io_path = HERE.parent / "bench_qwen4" / "systems_io_profile.json"
    nusa_pareto_path = HERE.parent / "quant_nusa" / "pareto_eval_metrics.json"
    if bench_sum_path.is_file() and bench_io_path.is_file():
        bs = json.loads(bench_sum_path.read_text(encoding="utf-8"))["models"]
        bio = json.loads(bench_io_path.read_text(encoding="utf-8"))
        q_emp = q35["empirical_gpu_run"]
        for mode, bkey in [("stock", "qwen4_3p5_10p6gb_stock"), ("fast", "qwen4_3p5_10p6gb_fast")]:
            assert q_emp[mode]["overall_n120_acc"] == bs[bkey]["overall"]["accuracy"]
            assert q_emp[mode]["warm_tok_s"] == bio[bkey]["warm_summary"]["mean_decode_tok_per_s"]
            assert q_emp[mode]["cold_total_read_bytes_mb_per_tok"] == bio[bkey]["cold_summary"]["mean_total_read_bytes_mb_per_tok"]
            assert q_emp[mode]["warm_decode_rchar_mb_per_tok"] == bio[bkey]["warm_summary"]["mean_decode_rchar_mb_per_tok"]
        q11_emp = by_repo["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB"]["empirical_gpu_run"]
        assert q11_emp["overall_n120_acc"] == bs["qwen4_11p4gb"]["overall"]["accuracy"]
        assert q11_emp["warm_tok_s"] == bio["qwen4_11p4gb"]["warm_summary"]["mean_decode_tok_per_s"]
        ng_emp = by_repo["ridloabelian/nusaagent-qwen3-4b-gguf"]["empirical_gpu_run"]
        assert ng_emp["overall_n120_acc"] == bs["nusaagent_4b_q4km"]["overall"]["accuracy"]
        assert ng_emp["warm_tok_s"] == bio["nusaagent_4b_q4km"]["warm_summary"]["mean_decode_tok_per_s"]

    if nusa_pareto_path.is_file():
        np_m = json.loads(nusa_pareto_path.read_text(encoding="utf-8"))["models"]
        mq_emp = by_repo["ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf"]["empirical_gpu_run"]
        assert abs(mq_emp["lamq_tier_b"]["size_gb"] - np_m["lamq_tier_b"]["size_gb"]) < 5e-4
        assert mq_emp["lamq_tier_b"]["overall_acc"] == np_m["lamq_tier_b"]["overall"]["overall_success_rate"]
        assert mq_emp["lamq_tier_b"]["median_decode_tok_s"] == np_m["lamq_tier_b"]["throughput"]["single_stream_decode_tok_s_median"]
        assert abs(mq_emp["lamq_tier_a"]["size_gb"] - np_m["lamq_tier_a"]["size_gb"]) < 5e-4
        assert mq_emp["lamq_tier_a"]["overall_acc"] == np_m["lamq_tier_a"]["overall"]["overall_success_rate"]
        assert mq_emp["naive_q2_k"]["overall_acc"] == np_m["naive_q2_k"]["overall"]["overall_success_rate"]
    return data


def verify_js_syntax_and_engine() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary is required for app.js syntax & physics verification"

    subprocess.run([node_bin, "--check", str(HERE / "app.js")], check=True)

    node_script = r"""
const assert = require("assert");
const eng = require("./app.js");

assert.strictEqual(eng.DEVICES.length, 10, "Expected 10 real hardware profiles");
assert.strictEqual(Object.keys(eng.PRESETS).length, 6, "Expected 6 model presets");
assert.deepStrictEqual(
  eng.CONTEXT_STOPS.map((s) => s.tokens),
  [2048, 8192, 32768, 131072, 262144, 1048576]
);

// 1. Wilson CI checks
const ci14 = eng.wilsonCI(88.59, 263);
const ciBf16 = eng.wilsonCI(87.07, 263);
assert(Math.abs(ci14.lowerPct - 84.18) < 0.05, `Unexpected 14.7GB lower CI: ${ci14.lowerPct}`);
assert(Math.abs(ci14.upperPct - 91.89) < 0.05, `Unexpected 14.7GB upper CI: ${ci14.upperPct}`);
assert(Math.abs(ciBf16.lowerPct - 82.47) < 0.05, `Unexpected BF16 lower CI: ${ciBf16.lowerPct}`);
assert(Math.abs(ciBf16.upperPct - 90.60) < 0.05, `Unexpected BF16 upper CI: ${ciBf16.upperPct}`);
assert(ci14.lowerPct <= ciBf16.upperPct && ciBf16.lowerPct <= ci14.upperPct, "88.59 vs 87.07 @ N=263 must overlap");
const zt = eng.twoPropZTest(88.59, 263, 87.07, 263);
assert(zt.pValue > 0.5, `Expected non-significant p > 0.5 for 88.59 vs 87.07 @ N=263, got ${zt.pValue}`);

// 2. Flash-offload physics & context sizer checks
const qwenSplit = eng.PRESETS["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"];
const qwen14 = eng.PRESETS["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"];
const nusa = eng.PRESETS["ridloabelian/nusaagent-qwen3-4b-gguf"];
const inkling = eng.PRESETS["shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"];

assert.strictEqual(qwenSplit.pleGB, 6.8762);
assert.strictEqual(qwenSplit.embedGB, 0.1908);
assert(Math.abs(qwenSplit.coldExpertsGB + qwenSplit.pleGB + qwenSplit.embedGB - qwenSplit.flashColdGB) < 1e-3);

const ciMixed = eng.wilsonCI(93.81, 420);
const ciNaive = eng.wilsonCI(45.71, 420);
assert(ciMixed.lowerPct > ciNaive.upperPct, "LAMQ Mixed 2.6bpw must cleanly separate from naive Q2_K");

const devMap = Object.fromEntries(eng.DEVICES.map((d) => [d.id, d]));

const budgetSim = eng.simulateFlashPhysics(qwenSplit, devMap.budget_android_6gb, 141.0, 0, 8192, "FP16", 0.256);
assert(Math.abs(budgetSim.ioCeilingTokS - 220 / 141.0) < 1e-4);
assert.strictEqual(budgetSim.gbPer1kTokens, 141.0);
assert.strictEqual(budgetSim.status, "OOM / JETSAM KILL", "3.5-10.6GB + 0.256 LRU + 0.22 KV exceeds 3.4 GB usable on 6GB Android");

const iphoneStock = eng.simulateFlashPhysics(qwenSplit, devMap.iphone_8gb, 141.0, 0, 8192, "FP16", 0.256);
assert(Math.abs(iphoneStock.ioCeilingTokS - 1600 / 141.0) < 1e-4);
assert.strictEqual(iphoneStock.status, "FLASH-IO BOTTLENECKED");

const iphone1M = eng.simulateFlashPhysics(qwenSplit, devMap.iphone_8gb, 59.3, 0, 1048576, "FP16", 0.256);
assert.strictEqual(iphone1M.status, "OOM / JETSAM KILL");
assert(iphone1M.mem.kvAndStateGB > 20.0, "1M context FP16 KV on Qwen4 must exceed 20 GB");

const nusaIphone = eng.simulateFlashPhysics(nusa, devMap.iphone_8gb, 0.0, 0, 8192, "Q8_0", 0.0);
assert.strictEqual(nusaIphone.status, "RUNS IN RAM");
assert.strictEqual(nusaIphone.gbPer1kTokens, 0.0);

const qwen14Air16 = eng.simulateFlashPhysics(qwen14, devMap.macbook_air_16gb, 0.001, 0, 8192, "FP16", 0.0);
assert.strictEqual(qwen14Air16.status, "OOM / JETSAM KILL");

const qwen14Pro24 = eng.simulateFlashPhysics(qwen14, devMap.macbook_pro_24gb, 0.001, 0, 32768, "FP16", 0.0);
assert.strictEqual(qwen14Pro24.status, "RUNS IN RAM");

// 3. Silent capability diff checks
const qwenDiffs = eng.computeCapabilityDiff(qwenSplit, "auto");
assert(qwenDiffs.some((d) => /vision_config/i.test(d.detail)), "Must flag stripped vision_config on Qwen4");
assert(qwenDiffs.some((d) => /runtime_swift/i.test(d.detail)), "Must flag missing iOS/Android runtime on qwen4_moe");
assert(qwenDiffs.some((d) => /18\.56/.test(d.detail)), "Must flag 18.56 GB real disk footprint vs 10.6 GB headline");

const inkDiffs = eng.computeCapabilityDiff(inkling, "auto");
assert(inkDiffs.some((d) => /--codec latin/i.test(d.title)), "Must flag --codec latin on Inkling-2-Mini");

console.log(JSON.stringify({
  wilson_14_7: [Number(ci14.lowerPct.toFixed(2)), Number(ci14.upperPct.toFixed(2))],
  wilson_bf16: [Number(ciBf16.lowerPct.toFixed(2)), Number(ciBf16.upperPct.toFixed(2))],
  z_test_p: Number(zt.pValue.toFixed(4)),
  iphone_stock_io_ceiling: Number(iphoneStock.ioCeilingTokS.toFixed(2)),
  nusa_iphone_status: nusaIphone.status,
  qwen_1m_kv_gb: Number(iphone1M.mem.kvAndStateGB.toFixed(2))
}));
"""
    proc = subprocess.run(
        [node_bin, "-e", node_script],
        cwd=str(HERE),
        check=True,
        capture_output=True,
        text=True,
    )
    js_summary = json.loads(proc.stdout.strip())
    py_lo, py_hi = wilson_ci(0.8859, 263)
    assert abs(py_lo * 100 - js_summary["wilson_14_7"][0]) < 0.02
    assert abs(py_hi * 100 - js_summary["wilson_14_7"][1]) < 0.02
    print("JS engine verification summary:", json.dumps(js_summary))


def main() -> int:
    verify_files_exist()
    verify_readme_and_html()
    data = verify_empirical_json()
    verify_js_syntax_and_engine()
    print(f"ALL SPACE CHECKS PASSED ({len(data['models'])} audited models verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
