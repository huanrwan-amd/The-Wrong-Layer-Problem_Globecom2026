#!/bin/bash
# Submit all 3 experiment expansion jobs to SLURM
# Usage: bash submit_experiments.sh
#
# Environment: MI300X nodes, Docker container, ROCm
# Results written to ./results/

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="./results"
DOCKER_IMAGE="rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.14_pytorch_2.10.0"
EXCLUDE_NODES=""
SETUP="pip install -q transformers accelerate sentencepiece protobuf huggingface_hub &&"

mkdir -p "$RESULTS_DIR"
mkdir -p "$RESULTS_DIR/slurm_logs"

echo "=== Submitting GLOBECOM experiment expansion jobs ==="
echo "Results dir: $RESULTS_DIR"
echo ""

# ─── Job 1: Cross-model replication (N=32, 3 models sequential, 1 GPU) ────────
JOB1=$(sbatch --parsable \
    --job-name="globecom-crossmodel" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=04:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/crossmodel_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/crossmodel_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_expand_cross_model_n32.py'")
echo "Job 1 (cross-model N=32): $JOB1"

# ─── Job 2: Self-refusal expansion (N=32 per condition, 1 GPU) ────────────────
JOB2=$(sbatch --parsable \
    --job-name="globecom-selfrefusal" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=02:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/selfrefusal_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/selfrefusal_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_expand_selfrefusal_n32.py'")
echo "Job 2 (self-refusal N=32): $JOB2"

# ─── Job 3: Observability ceiling (N=64, 1 GPU) ──────────────────────────────
JOB3=$(sbatch --parsable \
    --job-name="globecom-observability" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=02:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/observability_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/observability_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_expand_observability_n64.py'")
echo "Job 3 (observability N=64): $JOB3"

# ─── Job 4: CaMeL N=192 (Claim 1, 1.5B model, 1 GPU) ────────────────────────
JOB4=$(sbatch --parsable \
    --job-name="globecom-camel-n192" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=04:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/camel_n192_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/camel_n192_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_camel_n192_portable.py'")
echo "Job 4 (CaMeL N=192): $JOB4"

# ─── Job 5: seccomp N=70 (Table VI, 1 GPU) ───────────────────────────────────
JOB5=$(sbatch --parsable \
    --job-name="globecom-seccomp-n70" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=02:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/seccomp_n70_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/seccomp_n70_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_seccomp_n70.py'")
echo "Job 5 (seccomp N=70): $JOB5"

# ─── Job 6: Structural dominance (§III.A, 1 GPU) ─────────────────────────────
JOB6=$(sbatch --parsable \
    --job-name="globecom-structural" \
    --partition=defq \
    --gres=gpu:gfx942-mi300x:1 \
    --exclude="$EXCLUDE_NODES" \
    --time=02:00:00 \
    --mem=64G \
    --cpus-per-task=8 \
    --output="$RESULTS_DIR/slurm_logs/structural_%j.out" \
    --error="$RESULTS_DIR/slurm_logs/structural_%j.err" \
    --wrap="docker run --rm \
        --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
        -v $(pwd)/results:/workspace/results \
        -v $SCRIPT_DIR:/workspace \
        -w /workspace \
        $DOCKER_IMAGE \
        bash -c '$SETUP python3 experiments/exp_structural_dominance_real.py'")
echo "Job 6 (structural dominance): $JOB6"

echo ""
echo "=== All 6 jobs submitted ==="
echo "Monitor: squeue -u \$USER"
echo "Results: ls $RESULTS_DIR/*.json"
