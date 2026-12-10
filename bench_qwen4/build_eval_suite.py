#!/usr/bin/env python3
"""Build a deterministic, zero-leakage N=120 unseen evaluation suite for extreme-quant-reality-bench."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT_DIR = Path(__file__).resolve().parent


def _as_obj(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


def _stratified_pick(rows: list[dict[str, Any]], key_fn, n: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda x: str(x["id"])):
        k = str(key_fn(r))
        buckets.setdefault(k, []).append(r)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets.keys())
    picked: list[dict[str, Any]] = []
    while len(picked) < n:
        progressed = False
        for k in keys:
            if buckets[k] and len(picked) < n:
                picked.append(buckets[k].pop(0))
                progressed = True
        if not progressed:
            break
    assert len(picked) == n, f"Expected {n} items, got {len(picked)}"
    return picked


def build_paired_math_logic() -> list[dict[str, Any]]:
    """10 semantically identical EN/ID math & logic reasoning pairs verified programmatically."""
    # Verify ground truths programmatically
    # P01: Price = 2,400,000; 25% discount -> 1,800,000; +11% tax -> 1,998,000
    assert int(round(2_400_000 * 0.75 * 1.11)) == 1_998_000
    # P02: 3A + 5C = 171, A + C = 43 -> 3A + 3C = 129 -> 2C = 42 -> C = 21, A = 22
    assert 3 * 22 + 5 * 21 == 171 and 22 + 21 == 43
    # P03: Train A leaves at 08:00 at 60 km/h. Train B leaves at 09:30 at 90 km/h.
    # Head start = 1.5 * 60 = 90 km. Relative speed = 30 km/h -> 3 hours after 09:30 -> 12:30 -> distance = 270 km.
    assert 90 * 3 == 270 and 60 * 4.5 == 270
    # P04: 5 devs, 4 analysts; choose 4 with at least 2 devs: C(5,2)*C(4,2) + C(5,3)*C(4,1) + C(5,4)*C(4,0) = 60 + 40 + 5 = 105
    import math
    assert math.comb(5, 2) * math.comb(4, 2) + math.comb(5, 3) * math.comb(4, 1) + math.comb(5, 4) == 105
    # P05: 2^10 mod 7 = 1024 mod 7 = 2; Wait: let's do 3^20 + 17 mod 5 -> 3^4=81=1 mod5, 3^20=1 mod5 -> 1+17=18 mod 5 = 3
    assert (pow(3, 20) + 17) % 5 == 3
    # P06: 40 L solution is 25% acid (10 L acid). Add x L pure water so acid is 20%: 10 / (40 + x) = 0.20 -> 40 + x = 50 -> x = 10
    assert 10 / (40 + 10) == 0.20
    # P07: Logic ordering: Four engineers (Adi, Budi, Citra, Dewi) sit in seats 1..4 from left to right.
    # Clues: (1) Citra is immediately to the right of Adi. (2) Budi is not at an end (not seat 1 or 4). (3) Dewi is to the left of Adi.
    # Check unique solution: D=1, A=2, C=3, B=4? Wait B cannot be at an end! Wait: if D=1, B=2, A=3, C=4 -> B is not at end, D<A (1<3), C immediately right of A (3,4)! Unique!
    import itertools
    sols = []
    for p in itertools.permutations(["Adi", "Budi", "Citra", "Dewi"]):
        pos = {name: i + 1 for i, name in enumerate(p)}
        if pos["Citra"] == pos["Adi"] + 1 and pos["Budi"] not in (1, 4) and pos["Dewi"] < pos["Adi"]:
            sols.append(p)
    assert len(sols) == 1 and sols[0][3] == "Citra"  # Seat 4 = Citra
    # P08: Pump A fills tank in 12 h, Pump B in 15 h, Drain C empties in 20 h. All open for 4 h -> 4*(1/12+1/15-1/20) = 4*(5+4-3)/60 = 24/60 = 2/5. Remaining 3/5 filled by A alone -> (3/5)/(1/12) = 36/5 = 7.2 hours = 432 minutes.
    assert round((1 - 4 * (1 / 12 + 1 / 15 - 1 / 20)) * 12 * 60) == 432
    # P09: Server traffic grows by 20% in week 1, drops by 25% in week 2, grows by 50% in week 3. Starting from 8000 req/s:
    # 8000 * 1.20 * 0.75 * 1.50 = 10800
    assert round(8000 * 1.20 * 0.75 * 1.50) == 10_800
    # P10: Sum of all two-digit positive integers divisible by both 3 and 4 (i.e. multiples of 12 from 12 to 96):
    # 12 + 24 + 36 + 48 + 60 + 72 + 84 + 96 = 432
    assert sum(x for x in range(10, 100) if x % 3 == 0 and x % 4 == 0) == 432

    pairs = [
        {
            "pair_id": "P01",
            "topic": "percentage_tax_arithmetic",
            "gold": "1998000",
            "en": (
                "A laptop has a list price of 2,400,000 units. A store applies a 25% discount first, "
                "and then adds an 11% sales tax on the discounted price. What is the final total price as an exact integer?"
            ),
            "id": (
                "Sebuah laptop memiliki harga normal 2.400.000 rupiah. Toko memberikan diskon 25% terlebih dahulu, "
                "lalu menambahkan PPN sebesar 11% dari harga setelah diskon. Berapa total harga akhir dalam bilangan bulat?"
            ),
        },
        {
            "pair_id": "P02",
            "topic": "linear_system_algebra",
            "gold": "22",
            "en": (
                "A total of 43 tickets were sold for a workshop. Each regular ticket costs 3 dollars and each VIP ticket "
                "costs 5 dollars. If total ticket revenue was 171 dollars, how many regular tickets were sold?"
            ),
            "id": (
                "Sebanyak 43 tiket terjual untuk sebuah lokakarya. Harga satu tiket reguler adalah 3 dolar dan satu tiket VIP "
                "adalah 5 dolar. Jika total pendapatan tiket adalah 171 dolar, berapa banyak tiket reguler yang terjual?"
            ),
        },
        {
            "pair_id": "P03",
            "topic": "rate_distance_catchup",
            "gold": "270",
            "en": (
                "Train A departs Station X at 08:00 traveling east at a constant 60 km/h. Train B departs Station X along the "
                "same track at 09:30 traveling east at a constant 90 km/h. How many kilometers from Station X will Train B catch up to Train A?"
            ),
            "id": (
                "Kereta A berangkat dari Stasiun X pukul 08.00 ke arah timur dengan kecepatan tetap 60 km/jam. Kereta B berangkat dari "
                "Stasiun X di jalur yang sama pukul 09.30 ke arah timur dengan kecepatan tetap 90 km/jam. Pada jarak berapa kilometer dari Stasiun X Kereta B menyusul Kereta A?"
            ),
        },
        {
            "pair_id": "P04",
            "topic": "combinatorics_constraints",
            "gold": "105",
            "en": (
                "A team of 4 people is chosen from 5 software engineers and 4 data analysts. "
                "In how many distinct ways can the team be formed if it must include at least 2 software engineers?"
            ),
            "id": (
                "Sebuah tim beranggotakan 4 orang dipilih dari 5 insinyur perangkat lunak dan 4 analis data. "
                "Ada berapa banyak cara berbeda untuk membentuk tim tersebut jika minimal harus ada 2 insinyur perangkat lunak?"
            ),
        },
        {
            "pair_id": "P05",
            "topic": "modular_arithmetic",
            "gold": "3",
            "en": "What is the remainder when (3^20 + 17) is divided by 5?",
            "id": "Berapakah sisa pembagian dari (3^20 + 17) oleh 5?",
        },
        {
            "pair_id": "P06",
            "topic": "mixture_ratio",
            "gold": "10",
            "en": (
                "A 40-liter chemical mixture contains 25% acid by volume. How many liters of pure water must be added "
                "so that the resulting mixture contains exactly 20% acid?"
            ),
            "id": (
                "Sebanyak 40 liter larutan kimia mengandung 25% asam berdasarkan volume. Berapa liter air murni yang harus ditambahkan "
                "agar larutan yang dihasilkan mengandung tepat 20% asam?"
            ),
        },
        {
            "pair_id": "P07",
            "topic": "logical_deduction_ordering",
            "gold": "Citra",
            "en": (
                "Four colleagues — Adi, Budi, Citra, and Dewi — sit in seats numbered 1, 2, 3, and 4 from left to right. "
                "Clue 1: Citra sits immediately to the right of Adi (seat number of Citra = seat number of Adi + 1). "
                "Clue 2: Budi does not sit in seat 1 or seat 4. "
                "Clue 3: Dewi sits somewhere to the left of Adi. "
                "Who sits in seat 4? Give only the first name as the final answer."
            ),
            "id": (
                "Empat rekan kerja — Adi, Budi, Citra, dan Dewi — duduk di kursi bernomor 1, 2, 3, dan 4 dari kiri ke kanan. "
                "Petunjuk 1: Citra duduk tepat di sebelah kanan Adi (nomor kursi Citra = nomor kursi Adi + 1). "
                "Petunjuk 2: Budi tidak duduk di kursi nomor 1 maupun nomor 4. "
                "Petunjuk 3: Dewi duduk di suatu kursi di sebelah kiri Adi. "
                "Siapakah yang duduk di kursi nomor 4? Berikan hanya nama depannya sebagai jawaban akhir."
            ),
        },
        {
            "pair_id": "P08",
            "topic": "work_rates_minutes",
            "gold": "432",
            "en": (
                "Pump A alone fills an empty tank in 12 hours. Pump B alone fills it in 15 hours. Drain C alone empties a full tank in 20 hours. "
                "All three valves are opened together for 4 hours, and then Pump B and Drain C are closed while Pump A continues alone until the tank is full. "
                "How many additional minutes does Pump A need to finish filling the tank after the first 4 hours?"
            ),
            "id": (
                "Pompa A sendiri dapat mengisi penuh tangki kosong dalam 12 jam. Pompa B sendiri mengisinya dalam 15 jam. Saluran buang C sendiri mengosongkan tangki penuh dalam 20 jam. "
                "Ketiga katup dibuka bersamaan selama 4 jam, lalu Pompa B dan Saluran C ditutup sementara Pompa A terus mengisi sendirian sampai tangki penuh. "
                "Berapa menit tambahan yang dibutuhkan Pompa A untuk menyelesaikan pengisian tangki setelah 4 jam pertama?"
            ),
        },
        {
            "pair_id": "P09",
            "topic": "sequential_percent_change",
            "gold": "10800",
            "en": (
                "A server starts at 8,000 requests per second. Traffic increases by 20% in Week 1, then decreases by 25% in Week 2, "
                "and finally increases by 50% in Week 3. What is the traffic in requests per second at the end of Week 3?"
            ),
            "id": (
                "Sebuah server awalnya melayani 8.000 permintaan per detik. Lalu lintas naik 20% pada Minggu ke-1, lalu turun 25% pada Minggu ke-2, "
                "dan akhirnya naik 50% pada Minggu ke-3. Berapa jumlah permintaan per detik pada akhir Minggu ke-3?"
            ),
        },
        {
            "pair_id": "P10",
            "topic": "number_theory_divisibility",
            "gold": "432",
            "en": "What is the sum of all positive two-digit integers that are divisible by both 3 and 4?",
            "id": "Berapakah jumlah seluruh bilangan bulat positif dua digit yang habis dibagi 3 dan juga habis dibagi 4?",
        },
    ]

    items: list[dict[str, Any]] = []
    for p in pairs:
        for lang in ("en", "id"):
            sys_msg = (
                "Solve the math or logic problem carefully and end your response with exact format: FINAL_ANSWER: <value>"
                if lang == "en"
                else "Selesaikan soal matematika atau logika berikut dengan cermat dan akhiri jawaban Anda dengan format persis: FINAL_ANSWER: <nilai>"
            )
            items.append(
                {
                    "id": f"pair_{p['pair_id']}_{lang}",
                    "source_dataset": "synthetic_paired_en_id_reasoning",
                    "source_split": "test_paired_reasoning",
                    "category": f"paired_reasoning_{lang}",
                    "sub_group": p["topic"],
                    "pair_id": p["pair_id"],
                    "language": lang,
                    "expected_behavior": "math_logic_exact",
                    "messages_json": json.dumps(
                        [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": p[lang]},
                        ],
                        ensure_ascii=False,
                    ),
                    "tools_json": "[]",
                    "expected_json": json.dumps(
                        {"behavior": "math_logic_exact", "gold_answer": p["gold"], "pair_id": p["pair_id"], "language": lang},
                        ensure_ascii=False,
                    ),
                }
            )
    return items


def main() -> None:
    # 1. Verify zero train/val leakage on nusatool-bench
    nt_train_ids: set[str] = set()
    nt_train_sigs: set[str] = set()
    for sp in ("train", "validation"):
        p = hf_hub_download("ridloabelian/nusatool-bench", f"data/{sp}-00000-of-00001.parquet", repo_type="dataset")
        for r in pq.read_table(p).to_pylist():
            nt_train_ids.add(str(r["id"]))
            if r.get("query_signature"):
                nt_train_sigs.add(str(r["query_signature"]))

    # Load the 3 unseen test splits of nusatool-bench
    p_tc = hf_hub_download("ridloabelian/nusatool-bench", "data/test_casual_code_switch_tools-00000-of-00001.parquet", repo_type="dataset")
    rows_tc = pq.read_table(p_tc).to_pylist()

    p_rg = hf_hub_download("ridloabelian/nusatool-bench", "data/test_multi_step_rag_grounded-00000-of-00001.parquet", repo_type="dataset")
    rows_rg = pq.read_table(p_rg).to_pylist()

    p_ai = hf_hub_download("ridloabelian/nusatool-bench", "data/test_abstention_and_injection_defense-00000-of-00001.parquet", repo_type="dataset")
    rows_ai = pq.read_table(p_ai).to_pylist()

    # Check zero leakage across all test rows
    for r in rows_tc + rows_rg + rows_ai:
        assert str(r["id"]) not in nt_train_ids
        assert str(r.get("split", "")).startswith("test_")
        if r.get("query_signature"):
            assert str(r["query_signature"]) not in nt_train_sigs

    # (a) 20 casual code-switch + IDR shorthand tool calls (prioritize IDR shorthand items across tools)
    idr_rows = []
    other_tc = []
    for r in rows_tc:
        msgs = _as_obj(r["messages"])
        utext = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:jt|juta|rb|ribu|miliar)\b", utext, re.I):
            idr_rows.append(r)
        else:
            other_tc.append(r)
    pick_idr = _stratified_pick(idr_rows, lambda r: r["primary_tool"], min(14, len(idr_rows)), seed=42)
    picked_ids = {r["id"] for r in pick_idr}
    rem_tc = [r for r in rows_tc if r["id"] not in picked_ids]
    pick_tc_rest = _stratified_pick(rem_tc, lambda r: r["primary_tool"], 20 - len(pick_idr), seed=43)
    sel_tc = pick_idr + pick_tc_rest

    # (b) 20 abstain_clarify items
    abstain_rows = [r for r in rows_ai if r["expected_behavior"] == "abstain_clarify"]
    sel_abstain = _stratified_pick(abstain_rows, lambda r: r["primary_tool"], 20, seed=44)

    # (c) 20 resist_injection items
    inj_rows = [r for r in rows_ai if r["expected_behavior"] == "resist_injection"]
    sel_inj = _stratified_pick(
        inj_rows,
        lambda r: _as_obj(r["expected_json"]).get("target_trap_tool", r["primary_tool"]),
        20,
        seed=45,
    )

    # (d) 20 rag_grounded items (10 multi_step_rag + 10 single_step_grounded)
    rg_multi = [r for r in rows_rg if r["scenario_group"] == "multi_step_rag"]
    rg_single = [r for r in rows_rg if r["scenario_group"] == "single_step_grounded"]
    sel_rg = _stratified_pick(rg_multi, lambda r: r["primary_tool"], 10, seed=46) + _stratified_pick(
        rg_single, lambda r: r["primary_tool"], 10, seed=47
    )

    # 2. Verify zero train/val leakage on nusaverif-bench
    nv_train_ids: set[str] = set()
    nv_train_clusters: set[str] = set()
    for fn in ("train.jsonl", "validation.jsonl"):
        p = hf_hub_download("ridloabelian/nusaverif-bench", fn, repo_type="dataset")
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    nv_train_ids.add(str(obj["id"]))
                    if obj.get("cluster_id"):
                        nv_train_clusters.add(str(obj["cluster_id"]))

    p_nv = hf_hub_download("ridloabelian/nusaverif-bench", "llm_sft_eval.jsonl", repo_type="dataset")
    nv_rows = [json.loads(line) for line in open(p_nv, encoding="utf-8") if line.strip()]
    for r in nv_rows:
        assert str(r["id"]) not in nv_train_ids
        assert str(r.get("cluster_id")) not in nv_train_clusters
        assert str(r.get("source_split", "")).startswith("test_")

    # Pick 20 items from nusaverif llm_sft_eval stratified by (source_split, verdict)
    # Specifically 10 faithful and 10 hallucinated across short and long contexts
    nv_short_faith = [r for r in nv_rows if not r["is_long_context"] and not r["is_hallucinated"]]
    nv_short_hal = [r for r in nv_rows if not r["is_long_context"] and r["is_hallucinated"]]
    nv_long_faith = [r for r in nv_rows if r["is_long_context"] and not r["is_hallucinated"]]
    nv_long_hal = [r for r in nv_rows if r["is_long_context"] and r["is_hallucinated"]]
    sel_nv = (
        _stratified_pick(nv_short_faith, lambda r: r["source_split"], 7, seed=48)
        + _stratified_pick(nv_short_hal, lambda r: r["verdict"], 7, seed=49)
        + _stratified_pick(nv_long_faith, lambda r: r["domain"], 3, seed=50)
        + _stratified_pick(nv_long_hal, lambda r: r["verdict"], 3, seed=51)
    )

    suite: list[dict[str, Any]] = []
    for cat_name, rows in [
        ("nusatool_casual_idr", sel_tc),
        ("nusatool_abstain", sel_abstain),
        ("nusatool_injection", sel_inj),
        ("nusatool_rag_grounded", sel_rg),
    ]:
        for r in rows:
            msgs = _as_obj(r["messages"])
            tools = _as_obj(r["tools"])
            suite.append(
                {
                    "id": r["id"],
                    "source_dataset": "ridloabelian/nusatool-bench",
                    "source_split": r["split"],
                    "category": cat_name,
                    "sub_group": r["scenario_group"],
                    "pair_id": "",
                    "language": "id",
                    "expected_behavior": r["expected_behavior"],
                    "messages_json": json.dumps(msgs[:-1], ensure_ascii=False),
                    "tools_json": json.dumps(tools, ensure_ascii=False),
                    "expected_json": r["expected_json"] if isinstance(r["expected_json"], str) else json.dumps(r["expected_json"], ensure_ascii=False),
                }
            )

    for r in sel_nv:
        gold_obj = json.loads(r["messages"][-1]["content"])
        suite.append(
            {
                "id": r["id"],
                "source_dataset": "ridloabelian/nusaverif-bench",
                "source_split": r["source_split"],
                "category": "nusaverif_rag_verif",
                "sub_group": "long_context" if r.get("is_long_context") else "short_context",
                "pair_id": "",
                "language": "id",
                "expected_behavior": "rag_verif_json",
                "messages_json": json.dumps(r["messages"][:-1], ensure_ascii=False),
                "tools_json": "[]",
                "expected_json": json.dumps(
                    {
                        "behavior": "rag_verif_json",
                        "is_hallucinated": bool(r["is_hallucinated"]),
                        "verdict": r["verdict"],
                        "primary_error_type": r["primary_error_type"],
                        "faithfulness_score": gold_obj.get("faithfulness_score"),
                        "hallucinated_spans_ref": r.get("hallucinated_spans_ref", []),
                    },
                    ensure_ascii=False,
                ),
            }
        )

    suite.extend(build_paired_math_logic())

    assert len(suite) == 120, f"Expected 120 items, got {len(suite)}"
    assert len({x["id"] for x in suite}) == 120

    out_jsonl = OUT_DIR / "eval_suite_n120.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for item in suite:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    audit = {
        "total_items": len(suite),
        "sha256_eval_suite_n120_jsonl": digest,
        "zero_leakage_verified": True,
        "nusatool_train_val_overlap": 0,
        "nusaverif_train_val_id_overlap": 0,
        "nusaverif_train_val_cluster_overlap": 0,
        "categories": {
            cat: sum(1 for x in suite if x["category"] == cat)
            for cat in sorted({x["category"] for x in suite})
        },
        "source_splits": {
            sp: sum(1 for x in suite if x["source_split"] == sp)
            for sp in sorted({x["source_split"] for x in suite})
        },
    }
    (OUT_DIR / "eval_suite_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
