#!/usr/bin/env python3
"""Generate the 1200x630 QuantReality technical overview thumbnail PNG.

Uses pure Python stdlib + HTML5/SVG rendered cleanly via headless Chromium so
the diagram preserves crisp anti-aliased vector typography and exact 1200x630
pixel dimensions. Supports `--metrics-json` in Phase 2 to overlay verified
live empirical measurements from `bench-qwen4` and `quant-nusa`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "posts_articles"
    / "2026-12-10-extreme-quant-reality-thumbnail.png"
)

DEFAULT_METRICS: dict[str, Any] = {
    "phase": "phase2_verified",
    "subtitle_badge": "QUANTREALITY · FLASH-OFFLOAD & MIXED-QUANT AUDIT",
    "io_line1": "• stock: 200.3 MB/t rchar | 1.24 tok/s warm · 1.25 cold (60.8 MB/t disk)",
    "io_line2": "• fast: 69.4 MB/t rchar (2.89×↓) | 1.50 tok/s | 11.4G: 31.5 · 4B: 77.1 tok/s",
    "qwen4_id_tool_acc": "88.0% / 82.0%",
    "nusa_q4km_tool_acc": "100.0% ID",
    "nusa_mixed_a_size": "1.55 GB",
    "nusa_mixed_a_acc": "93.81%",
    "nusa_mixed_b_size": "1.95 GB",
    "nusa_mixed_b_acc": "99.76%",
    "naive_q2k_acc": "45.71%",
}


def build_html(metrics: dict[str, Any]) -> str:
    """Build deterministic 1200x630 SVG-in-HTML diagram."""
    badge = html.escape(str(metrics.get("subtitle_badge", DEFAULT_METRICS["subtitle_badge"])))
    is_phase2 = metrics.get("phase") == "phase2_verified"

    io_line1 = html.escape(str(metrics.get("io_line1", DEFAULT_METRICS["io_line1"])))
    io_line2 = html.escape(str(metrics.get("io_line2", DEFAULT_METRICS["io_line2"])))
    qwen4_id = html.escape(str(metrics.get("qwen4_id_tool_acc", DEFAULT_METRICS["qwen4_id_tool_acc"])))
    nusa_q4 = html.escape(str(metrics.get("nusa_q4km_tool_acc", DEFAULT_METRICS["nusa_q4km_tool_acc"])))
    tier_a_sz = html.escape(str(metrics.get("nusa_mixed_a_size", DEFAULT_METRICS["nusa_mixed_a_size"])))
    tier_a_acc = html.escape(str(metrics.get("nusa_mixed_a_acc", DEFAULT_METRICS["nusa_mixed_a_acc"])))
    tier_b_sz = html.escape(str(metrics.get("nusa_mixed_b_size", DEFAULT_METRICS["nusa_mixed_b_size"])))
    tier_b_acc = html.escape(str(metrics.get("nusa_mixed_b_acc", DEFAULT_METRICS["nusa_mixed_b_acc"])))
    naive_acc = html.escape(str(metrics.get("naive_q2k_acc", DEFAULT_METRICS["naive_q2k_acc"])))

    status_tag = "VERIFIED L4 + GGUF AUDIT" if is_phase2 else "PHASE 1 ARCHITECTURAL PREVIEW"
    status_color = "#10b981" if is_phase2 else "#f59e0b"

    pareto_note = (
        "Unseen zero-leakage test splits · NVIDIA L4 · 0.0% repetition loops"
        if is_phase2
        else "*Baseline reference; Phase 2 GPU/GGUF metrics pending"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 630px;
    overflow: hidden;
    background: #070e18;
    font-family: "Inter", "DejaVu Sans", "Liberation Sans", system-ui, -apple-system, sans-serif;
    color: #e6eef8;
  }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <radialGradient id="bgGlow1" cx="22%" cy="22%" r="60%">
      <stop offset="0%" stop-color="#0f2942" stop-opacity="0.85"/>
      <stop offset="60%" stop-color="#081322" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#060b14" stop-opacity="1"/>
    </radialGradient>
    <radialGradient id="bgGlow2" cx="82%" cy="68%" r="52%">
      <stop offset="0%" stop-color="#0d353a" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#060b14" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="titleGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="55%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#818cf8"/>
    </linearGradient>
    <linearGradient id="cardBg" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#0f1b2d" stop-opacity="0.92"/>
      <stop offset="100%" stop-color="#0b1423" stop-opacity="0.96"/>
    </linearGradient>
    <linearGradient id="ramBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="flashBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#ef4444"/>
    </linearGradient>
    <linearGradient id="pleBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
    <linearGradient id="cyanBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0ea5e9"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <pattern id="grid" width="36" height="36" patternUnits="userSpaceOnUse">
      <path d="M 36 0 L 0 0 0 36" fill="none" stroke="#1e3a5f" stroke-opacity="0.16" stroke-width="1"/>
    </pattern>
  </defs>

  <!-- Background -->
  <rect width="1200" height="630" fill="url(#bgGlow1)"/>
  <rect width="1200" height="630" fill="url(#bgGlow2)"/>
  <rect width="1200" height="630" fill="url(#grid)"/>

  <!-- Top Header Pill -->
  <rect x="44" y="34" width="446" height="28" rx="14" fill="#0d2238" stroke="#1e4976" stroke-width="1"/>
  <circle cx="62" cy="48" r="4.5" fill="{status_color}"/>
  <text x="76" y="52" font-size="11.5" font-weight="700" letter-spacing="1.1" fill="#93c5fd">{badge}</text>

  <!-- Status Badge Top-Right -->
  <rect x="920" y="34" width="236" height="28" rx="14" fill="#0d1d30" stroke="{status_color}" stroke-opacity="0.55" stroke-width="1"/>
  <circle cx="938" cy="48" r="4" fill="{status_color}"/>
  <text x="950" y="52" font-size="11" font-weight="700" letter-spacing="0.8" fill="{status_color}">{status_tag}</text>

  <!-- Main Title -->
  <text x="44" y="106" font-size="40" font-weight="800" fill="url(#titleGrad)" letter-spacing="-0.6">Extreme Quantization</text>
  <text x="44" y="150" font-size="38" font-weight="800" fill="#f8fafc" letter-spacing="-0.6">Reality Check</text>
  <text x="44" y="179" font-size="14" font-weight="500" fill="#94a3b8">
    Resident RAM vs. Cold os.pread Flash I/O &amp; Sub-2GB Edge Pareto
  </text>

  <!-- Left Panel: Storage & Flash I/O Breakdown -->
  <rect x="44" y="204" width="548" height="390" rx="14" fill="url(#cardBg)" stroke="#1e3a5f" stroke-width="1.2"/>
  <text x="66" y="234" font-size="15" font-weight="700" fill="#e2e8f0">1. Memory vs. Total Disk &amp; Cold Flash Traffic</text>
  <text x="66" y="253" font-size="11.5" fill="#7dd3fc">From manifest.json + runtime_cuda/qwen4/codec.py (4096B pread)</text>

  <!-- Legend -->
  <rect x="66" y="268" width="12" height="10" rx="2" fill="url(#ramBar)"/>
  <text x="84" y="277" font-size="11" fill="#cbd5e1">Resident RAM</text>
  <rect x="174" y="268" width="12" height="10" rx="2" fill="url(#flashBar)"/>
  <text x="192" y="277" font-size="11" fill="#cbd5e1">Cold Experts (Disk)</text>
  <rect x="314" y="268" width="12" height="10" rx="2" fill="url(#pleBar)"/>
  <text x="332" y="277" font-size="11" fill="#cbd5e1">PLE N-gram + Embed (Disk)</text>

  <!-- Bar 1: Qwen4 3.5-10.6GB (Total 18.56 GB: 2.90 RAM + 8.55 Cold + 7.07 PLE/Embed) -->
  <!-- Scale: 1 GB = 26.8 px (18.56 GB = 497 px; x=66..563) -->
  <text x="66" y="310" font-size="12.5" font-weight="700" fill="#f1f5f9">Qwen4-35B-A3B Split ("3.5-10.6GB")</text>
  <text x="570" y="310" font-size="12" font-weight="700" fill="#fb923c" text-anchor="end">18.56 GB Disk</text>
  <rect x="66" y="320" width="504" height="22" rx="5" fill="#132238"/>
  <rect x="66" y="320" width="78" height="22" rx="4" fill="url(#ramBar)"/>
  <rect x="146" y="320" width="229" height="22" rx="2" fill="url(#flashBar)"/>
  <rect x="377" y="320" width="189" height="22" rx="4" fill="url(#pleBar)"/>
  <text x="74" y="335" font-size="10.5" font-weight="700" fill="#042f2e">2.90G</text>
  <text x="228" y="335" font-size="10.5" font-weight="700" fill="#fff7ed">8.55G Cold</text>
  <text x="438" y="335" font-size="10.5" font-weight="700" fill="#451a03">7.07G PLE</text>
  <text x="66" y="359" font-size="11" fill="#94a3b8">
    1,345 hot / 8,895 cold experts · 15.62 GB cold flash · +256 MB LRU + ~0.45 GB KV
  </text>

  <!-- Bar 2: Qwen4 11.4GB (Total 18.42 GB: 11.35 RAM + 7.07 PLE/Embed) -->
  <text x="66" y="392" font-size="12.5" font-weight="700" fill="#f1f5f9">Qwen4-35B-A3B Distilled (11.4GB)</text>
  <text x="570" y="392" font-size="12" font-weight="700" fill="#38bdf8" text-anchor="end">18.42 GB Disk</text>
  <rect x="66" y="402" width="504" height="22" rx="5" fill="#132238"/>
  <rect x="66" y="402" width="304" height="22" rx="4" fill="url(#cyanBar)"/>
  <rect x="372" y="402" width="189" height="22" rx="4" fill="url(#pleBar)"/>
  <text x="150" y="417" font-size="10.5" font-weight="700" fill="#082f49">11.35 GB Resident Weights</text>
  <text x="434" y="417" font-size="10.5" font-weight="700" fill="#451a03">7.07G PLE</text>

  <!-- Bar 3: NusaAgent-4B Mixed-Quant Sub-2GB (0 Cold Flash) -->
  <text x="66" y="454" font-size="12.5" font-weight="700" fill="#34d399">NusaAgent-4B Mixed-Quant (Tier A / B)</text>
  <text x="570" y="454" font-size="12" font-weight="700" fill="#34d399" text-anchor="end">{tier_a_sz} / {tier_b_sz}</text>
  <rect x="66" y="464" width="504" height="22" rx="5" fill="#132238"/>
  <rect x="66" y="464" width="52" height="22" rx="4" fill="url(#ramBar)"/>
  <text x="128" y="479" font-size="11" font-weight="600" fill="#6ee7b7">100% In-RAM · 0.0 MB/token cold flash I/O · Full GGUF portability</text>

  <!-- Bottom I/O Callout Strip inside Left Panel -->
  <rect x="66" y="504" width="504" height="72" rx="9" fill="#0a1626" stroke="#1e3a5f" stroke-width="1"/>
  <text x="82" y="524" font-size="11.5" font-weight="700" fill="#f8fafc">Measured L4 Flash-Offload I/O (Warm vs. POSIX_FADV_DONTNEED)</text>
  <text x="82" y="544" font-size="11" fill="#fb923c">{io_line1}</text>
  <text x="82" y="563" font-size="11" fill="#fbbf24">{io_line2}</text>

  <!-- Right Panel: Wilson CI & Pareto Frontier -->
  <rect x="614" y="84" width="542" height="510" rx="14" fill="url(#cardBg)" stroke="#1e3a5f" stroke-width="1.2"/>
  <text x="636" y="114" font-size="15" font-weight="700" fill="#e2e8f0">2. Statistical Reality (95% Wilson CI) &amp; Edge Pareto</text>
  <text x="636" y="133" font-size="11.5" fill="#7dd3fc">N=263 English Reasoning CIs vs. Unseen Indonesian Tool-Calling</text>

  <!-- Sub-card A: N=263 95% Wilson CI Plot -->
  <rect x="636" y="148" width="498" height="196" rx="10" fill="#0a1524" stroke="#1b3554" stroke-width="1"/>
  <text x="652" y="169" font-size="12" font-weight="700" fill="#cbd5e1">Upstream N=263 Combined Accuracy (±95% Wilson CI)</text>
  <!-- Axis ticks 65% to 95%: x = 805 + (pct - 65) * 9.8 -->
  <line x1="805" y1="316" x2="1099" y2="316" stroke="#334155" stroke-width="1"/>
  <text x="805" y="331" font-size="10" fill="#64748b" text-anchor="middle">65%</text>
  <text x="854" y="331" font-size="10" fill="#64748b" text-anchor="middle">70%</text>
  <text x="903" y="331" font-size="10" fill="#64748b" text-anchor="middle">75%</text>
  <text x="952" y="331" font-size="10" fill="#64748b" text-anchor="middle">80%</text>
  <text x="1001" y="331" font-size="10" fill="#64748b" text-anchor="middle">85%</text>
  <text x="1050" y="331" font-size="10" fill="#64748b" text-anchor="middle">90%</text>
  <text x="1099" y="331" font-size="10" fill="#64748b" text-anchor="middle">95%</text>
  <!-- Vertical gridlines -->
  <line x1="854" y1="180" x2="854" y2="316" stroke="#1e293b" stroke-dasharray="3,3"/>
  <line x1="903" y1="180" x2="903" y2="316" stroke="#1e293b" stroke-dasharray="3,3"/>
  <line x1="952" y1="180" x2="952" y2="316" stroke="#1e293b" stroke-dasharray="3,3"/>
  <line x1="1001" y1="180" x2="1001" y2="316" stroke="#1e293b" stroke-dasharray="3,3"/>
  <line x1="1050" y1="180" x2="1050" y2="316" stroke="#1e293b" stroke-dasharray="3,3"/>

  <!-- Row 1: LAMQ 14.7GB 88.59% [84.18, 91.89] -->
  <text x="652" y="198" font-size="11" fill="#e2e8f0">LAMQ 14.7GB (88.6%)</text>
  <line x1="993" y1="194" x2="1069" y2="194" stroke="#38bdf8" stroke-width="2.5"/>
  <line x1="993" y1="189" x2="993" y2="199" stroke="#38bdf8" stroke-width="2"/>
  <line x1="1069" y1="189" x2="1069" y2="199" stroke="#38bdf8" stroke-width="2"/>
  <circle cx="1036" cy="194" r="4.5" fill="#38bdf8"/>

  <!-- Row 2: Original BF16 87.07% [82.48, 90.60] -->
  <text x="652" y="224" font-size="11" fill="#34d399" font-weight="600">BF16 69GB (87.1%)</text>
  <line x1="976" y1="220" x2="1056" y2="220" stroke="#34d399" stroke-width="2.5"/>
  <line x1="976" y1="215" x2="976" y2="225" stroke="#34d399" stroke-width="2"/>
  <line x1="1056" y1="215" x2="1056" y2="225" stroke="#34d399" stroke-width="2"/>
  <circle cx="1021" cy="220" r="4.5" fill="#34d399"/>

  <!-- Row 3: Split stock 85.17% [80.37, 88.96] -->
  <text x="652" y="250" font-size="11" fill="#e2e8f0">Split stock (85.2%)</text>
  <line x1="956" y1="246" x2="1040" y2="246" stroke="#818cf8" stroke-width="2.5"/>
  <line x1="956" y1="241" x2="956" y2="251" stroke="#818cf8" stroke-width="2"/>
  <line x1="1040" y1="241" x2="1040" y2="251" stroke="#818cf8" stroke-width="2"/>
  <circle cx="1003" cy="246" r="4.5" fill="#818cf8"/>

  <!-- Row 4: Unsloth IQ2_XXS 79.85% [74.59, 84.25] -->
  <text x="652" y="276" font-size="11" fill="#94a3b8">IQ2_XXS (79.9%)</text>
  <line x1="899" y1="272" x2="994" y2="272" stroke="#94a3b8" stroke-width="2.5"/>
  <line x1="899" y1="267" x2="899" y2="277" stroke="#94a3b8" stroke-width="2"/>
  <line x1="994" y1="267" x2="994" y2="277" stroke="#94a3b8" stroke-width="2"/>
  <circle cx="951" cy="272" r="4.5" fill="#94a3b8"/>

  <!-- Row 5: Split fast 74.90% [69.33, 79.76] -->
  <text x="652" y="302" font-size="11" fill="#fb923c">Split fast (74.9%)</text>
  <line x1="847" y1="298" x2="950" y2="298" stroke="#fb923c" stroke-width="2.5"/>
  <line x1="847" y1="293" x2="847" y2="303" stroke="#fb923c" stroke-width="2"/>
  <line x1="950" y1="293" x2="950" y2="303" stroke="#fb923c" stroke-width="2"/>
  <circle cx="902" cy="298" r="4.5" fill="#fb923c"/>

  <!-- Sub-card B: Unseen Indonesian Tool-Calling & Sub-2GB Mixed-Quant Pareto -->
  <rect x="636" y="358" width="498" height="218" rx="10" fill="#0a1524" stroke="#1b3554" stroke-width="1"/>
  <text x="652" y="381" font-size="12.5" font-weight="700" fill="#e2e8f0">ID Enterprise (N=100) &amp; Mixed-Quant Pareto (n=420)</text>
  <text x="652" y="398" font-size="10.5" fill="#94a3b8">{pareto_note}</text>

  <!-- 4 metric tiles inside Sub-card B -->
  <rect x="652" y="412" width="226" height="68" rx="8" fill="#0e1e33" stroke="#1e3a5f" stroke-width="1"/>
  <text x="664" y="432" font-size="11" font-weight="700" fill="#fb923c">Qwen4 3.5-10.6GB (stock / fast)</text>
  <text x="664" y="452" font-size="18" font-weight="800" fill="#f8fafc">{qwen4_id}</text>
  <text x="664" y="469" font-size="10.5" fill="#94a3b8">18.56 GB disk · 1.24–1.50 tok/s</text>

  <rect x="892" y="412" width="226" height="68" rx="8" fill="#0e2524" stroke="#10b981" stroke-opacity="0.55" stroke-width="1"/>
  <text x="904" y="432" font-size="11" font-weight="700" fill="#34d399">NusaAgent-4B Q4_K_M (2.50 GB)</text>
  <text x="904" y="452" font-size="18" font-weight="800" fill="#34d399">{nusa_q4}</text>
  <text x="904" y="469" font-size="10.5" fill="#94a3b8">90.0% N=120 · 77.1 tok/s · 0 MB/t I/O</text>

  <rect x="652" y="492" width="146" height="68" rx="8" fill="#181523" stroke="#475569" stroke-width="1"/>
  <text x="662" y="512" font-size="10.5" font-weight="700" fill="#cbd5e1">Naive Q2_K (1.67 GB)</text>
  <text x="662" y="534" font-size="17" font-weight="800" fill="#f87171">{naive_acc}</text>
  <text x="662" y="550" font-size="10" fill="#94a3b8">No imatrix · 96.5 tok/s</text>

  <rect x="808" y="492" width="150" height="68" rx="8" fill="#0e1e33" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1"/>
  <text x="818" y="512" font-size="10.5" font-weight="700" fill="#38bdf8">Mixed Tier A ({tier_a_sz})</text>
  <text x="818" y="534" font-size="17" font-weight="800" fill="#e0f2fe">{tier_a_acc}</text>
  <text x="818" y="550" font-size="10" fill="#94a3b8">+48.1 pp · 98.8 tok/s</text>

  <rect x="968" y="492" width="150" height="68" rx="8" fill="#0e2524" stroke="#34d399" stroke-opacity="0.55" stroke-width="1"/>
  <text x="978" y="512" font-size="10.5" font-weight="700" fill="#34d399">Mixed Tier B ({tier_b_sz})</text>
  <text x="978" y="534" font-size="17" font-weight="800" fill="#a7f3d0">{tier_b_acc}</text>
  <text x="978" y="550" font-size="10" fill="#94a3b8">BF16 parity · 87.7 tok/s</text>
</svg>
</body>
</html>
"""


def find_chromium() -> str:
    """Locate Chromium/Chrome executable cleanly without touching GUI display."""
    for name in ("chromium", "chromium-browser", "google-chrome"):
        path = shutil.which(name)
        if path:
            return path
    raise FileNotFoundError("Chromium executable not found on PATH; cannot render SVG/HTML thumbnail.")


def read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read PNG width and height directly from the IHDR chunk."""
    data = png_path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature in {png_path}")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def render_thumbnail(metrics: dict[str, Any], out_path: Path) -> tuple[int, int]:
    """Render HTML/SVG diagram via headless Chromium to a 1200x630 PNG."""
    chromium = find_chromium()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html(metrics)

    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env["BROWSER"] = "/bin/true"

    with tempfile.TemporaryDirectory(prefix="quantreality_thumb_") as tmpdir:
        tmp_path = Path(tmpdir)
        html_file = tmp_path / "thumbnail.html"
        user_data_dir = tmp_path / "chrome_profile"
        html_file.write_text(html_text, encoding="utf-8")

        cmd = [
            chromium,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1200,630",
            f"--user-data-dir={user_data_dir}",
            f"--screenshot={out_path}",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"Headless Chromium failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return read_png_dimensions(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 1200x630 QuantReality technical thumbnail PNG.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON metrics overlay.")
    args = parser.parse_args()

    metrics = dict(DEFAULT_METRICS)
    if args.metrics_json is not None:
        loaded = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        metrics.update(loaded)

    width, height = render_thumbnail(metrics, args.out)
    size_bytes = args.out.stat().st_size
    print(f"Generated {args.out} ({width}x{height}, {size_bytes} bytes)")
    if (width, height) != (1200, 630):
        raise SystemExit(f"Expected 1200x630 PNG, got {width}x{height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
