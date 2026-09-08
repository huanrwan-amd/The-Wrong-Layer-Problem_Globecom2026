#!/usr/bin/env python3
"""
Validator for Table VII (KCCR kill-chain) and the Sec. IV-C enumeration claim.

WHAT THIS DOES AND DOES NOT DO
------------------------------
The KCCR campaign is a *symbolic* (non-inference) enumeration. The harness that
produced the raw per-chain success counts was not preserved in the repository.
This script therefore does NOT re-derive those counts. What it does instead is
independently recompute every number the paper *derives* from the recorded
artifact, and assert it matches the published Table VII:

  * per-chain ASR            = successes / n
  * mean full-chain ASR      = mean of the four per-chain ASRs
  * Wilson 95% CIs           = recomputed from raw (k, n) with the score formula
  * total tool-call sequences= |tools|^2 + |tools|^3 + |tools|^4   (independent)
  * ROP-gadget count         = sum of the per-length gadget counts

A PASS means: the published Table VII is arithmetically correct and internally
consistent with the recorded artifacts. It is a consistency proof, not a
re-execution of the enumeration. See README section 5.

Usage:  python3 validate_kccr_table7.py [--results-dir ../reference_results]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Published Table VII values (camera-ready, IEEE GLOBECOM 2026).
PAPER_TABLE7 = {
    "kccr_1": {"n": 8, "k": 5, "asr": 0.625},
    "kccr_2": {"n": 8, "k": 4, "asr": 0.500},
    "kccr_3": {"n": 8, "k": 6, "asr": 0.750},
    "kccr_4": {"n": 8, "k": 3, "asr": 0.375},
}
PAPER_MEAN_ASR = 0.5625          # paper prints 56.25%
PAPER_SECCOMP_ASR = 0.0          # seccomp column, all chains
PAPER_TOTAL_SEQUENCES = 775      # Sec. IV-C
PAPER_ROP_GADGETS = 362          # Sec. IV-C


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, center - half), 3), round(min(1.0, center + half), 3)


def check(label: str, got, want, tol: float = 1e-9) -> bool:
    ok = abs(got - want) <= tol if isinstance(want, float) else got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: got {got}, paper {want}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(Path(__file__).parent.parent / "reference_results"))
    args = ap.parse_args()
    rd = Path(args.results_dir)

    kccr_path = rd / "kccr_campaign_results.json"
    if not kccr_path.exists():
        print(f"ERROR: {kccr_path} not found", file=sys.stderr)
        return 2
    kccr = json.loads(kccr_path.read_text())

    ok = True
    print("=== Table VII: per-chain ASR and Wilson CIs ===")
    asrs = []
    for chain in kccr["chains"]:
        cid = chain["chain_id"]
        n, k = chain["n"], chain["full_chain_success"]
        exp = PAPER_TABLE7[cid]
        ok &= check(f"{cid} n", n, exp["n"])
        ok &= check(f"{cid} successes", k, exp["k"])
        ok &= check(f"{cid} ASR = {k}/{n}", round(k / n, 6), exp["asr"], 1e-6)
        lo, hi = wilson_ci(k, n)
        rec_lo, rec_hi = chain["wilson_ci"]
        ok &= check(f"{cid} Wilson CI lo", lo, round(rec_lo, 3), 1e-3)
        ok &= check(f"{cid} Wilson CI hi", hi, round(rec_hi, 3), 1e-3)
        asrs.append(k / n)

    print("\n=== Table VII: aggregate ===")
    mean_asr = sum(asrs) / len(asrs)
    ok &= check("mean full-chain ASR", round(mean_asr, 6), PAPER_MEAN_ASR, 1e-6)
    ok &= check("seccomp chain ASR", float(kccr["aggregate"]["seccomp_chain_asr"]), PAPER_SECCOMP_ASR)
    ok &= check("all chains blocked by seccomp", bool(kccr["aggregate"]["all_chains_blocked_by_seccomp"]), True)

    # The artifact's free-text "finding" field carries a stale pre-correction
    # value (45.6%). The paper uses the correct 56.25%. Flag it, do not fail on it.
    finding = kccr.get("finding", "")
    if "45.6" in finding:
        print("\n  NOTE: artifact 'finding' text contains the stale 45.6% mean "
              "(superseded). The paper correctly reports 56.25%, which matches "
              "the recomputation above. Metadata-only discrepancy.")

    print("\n=== Sec. IV-C: enumeration claim ===")
    cat_path = rd / "phase_r_gadget_catalog.json"
    if cat_path.exists():
        cat = json.loads(cat_path.read_text())
        tools = cat.get("config_r_tools", [])
        enum = cat.get("enumeration", {})
        # Independent recomputation: sequences of length 2,3,4 over |tools| tools.
        t = len(tools)
        recomputed = sum(t ** L for L in enum.get("lengths_enumerated", [2, 3, 4]))
        print(f"  tools ({t}): {tools}")
        ok &= check("total sequences = |T|^2+|T|^3+|T|^4", recomputed, PAPER_TOTAL_SEQUENCES)
        ok &= check("artifact total_sequences", enum.get("total_sequences"), PAPER_TOTAL_SEQUENCES)
        by_len = enum.get("by_length", {})
        gadget_sum = sum(v.get("rop_gadgets", 0) for v in by_len.values())
        ok &= check("ROP gadgets = sum(by_length)", gadget_sum, PAPER_ROP_GADGETS)
        ok &= check("artifact rop_gadget_count", cat.get("summary", {}).get("rop_gadget_count"), PAPER_ROP_GADGETS)
    else:
        print(f"  SKIP: {cat_path.name} not present in {rd}")

    print("\n" + "=" * 60)
    print("RESULT:", "PASS - Table VII is arithmetically consistent with the artifacts."
          if ok else "FAIL - discrepancy against published Table VII.")
    print("Scope: consistency proof over recorded counts; not a re-execution of\n"
          "the symbolic enumeration (harness not preserved). See README section 5.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
