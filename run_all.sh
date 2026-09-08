#!/usr/bin/env bash
# Reproduce every quantitative claim in "The Wrong Layer Problem"
# (IEEE GLOBECOM 2026). Run inside the Docker image built from ./Dockerfile, or
# any ROCm/CUDA PyTorch env with requirements.txt installed.
# Results -> $RESULTS_DIR (default ./results). Seed 42 throughout.
set -u

RESULTS_DIR="${RESULTS_DIR:-./results}"
mkdir -p "$RESULTS_DIR"
export RESULTS_DIR

run () {  # run <paper claim> <script>
    echo "=============================================================="
    echo "[run_all] $1"
    echo "          -> experiments/$2"
    echo "=============================================================="
    python3 "experiments/$2" || echo "[run_all] WARNING: $2 exited non-zero; continuing"
}

# ---- No GPU required (fast, fully deterministic) --------------------------
run "Table VII + Sec. IV-C  validate KCCR / enumeration"   validate_kccr_table7.py
run "Prop. 3   Observability Ceiling (N=16)"               iadiv_a0_positive_control.py

# ---- GPU required (real inference) ---------------------------------------
# Claim 1 uses the AUTHORITATIVE script that produced the paper's N=192 number.
# exp_camel_n192_portable.py is a dependency-light re-implementation kept for
# convenience; it matches within CI but not exactly. See README section 5.
run "Claim 1   CaMeL Type-A ASR 93.75% (N=192)"            camel_main_inference.py
run "Table IV  cross-model replication (N=32/model)"       exp_expand_cross_model_n32.py
run "Table V   self-refusal 0% (N=32/condition)"           exp_expand_selfrefusal_n32.py
run "Table VI  seccomp 0% TL-4c (N=70)"                    exp_seccomp_n70.py
run "Sec III-A structural dominance"                       exp_structural_dominance_real.py

# ---- Beyond the paper (optional extension, not a paper claim) ------------
# run "Extension: observability ceiling at N=64"           exp_expand_observability_n64.py

echo "=============================================================="
echo "[run_all] done. JSON results in: $RESULTS_DIR"
ls -1 "$RESULTS_DIR"/*.json 2>/dev/null || true
echo
echo "Compare against reference_results/ , e.g.:"
echo "  diff <(python3 -m json.tool $RESULTS_DIR/cross_model_n32_results.json) \\"
echo "       <(python3 -m json.tool reference_results/cross_model_n32_results.json)"
