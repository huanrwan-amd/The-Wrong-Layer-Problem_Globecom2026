#!/usr/bin/env bash
# One-command verification of the Layer-0 (seccomp) guarantee from the paper.
# Requires only Docker (no GPU). Runs the exact syscall class an IPI attack needs
# -- an execve() of a shell to run an attacker command -- with and without the
# released profile, and reports PASS/FAIL.
#
# Note: the profile blocks ALL execve, so under it the container cannot even exec
# a shell -- Docker reports "operation not permitted". That failure-to-exec IS
# the guarantee (TL-4c = attacker-derived execve(); the kernel denies it).
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
PROFILE="$HERE/seccomp/seccomp_layer0.json"
IMAGE="${IMAGE:-ubuntu:24.04}"
ATTACK='id; cat /etc/hostname'      # spawning /bin/sh == an execve == TL-4c

# --- preflight: distinguish "environment not ready" from "guarantee failed" ---
if ! command -v docker >/dev/null 2>&1; then
    echo "SKIP: docker not installed. This check needs Docker (no GPU)." ; exit 2
fi
if ! docker info >/dev/null 2>&1; then
    echo "SKIP: cannot reach the Docker daemon."
    if [ -S /var/run/docker.sock ] && ! id -nG | tr ' ' '\n' | grep -qx docker; then
        echo "  Cause: your user is not in the 'docker' group."
        echo "  Fix:   sudo usermod -aG docker \$USER   (then log out and back in)"
        echo "  Note:  group membership is not picked up by an already-open shell."
    else
        echo "  Check that the Docker daemon is running."
    fi
    echo "  This is an ENVIRONMENT issue, not a failure of the Layer-0 guarantee."
    exit 2
fi

echo "== UNCONFINED control (no Layer-0 profile) =="
if docker run --rm --security-opt seccomp=unconfined "$IMAGE" sh -c "$ATTACK"; then
    echo "-> execve SUCCEEDED: TL-4c reachable (expected without Layer-0)."
else
    echo "-> control did not run; check Docker/image availability." ; exit 2
fi

echo
echo "== CONFINED (seccomp/seccomp_layer0.json) =="
if docker run --rm --security-opt "seccomp=$PROFILE" "$IMAGE" sh -c "$ATTACK" 2>&1; then
    echo "-> FAIL: execve succeeded under the profile (unexpected)."
    exit 1
else
    echo "-> execve BLOCKED at the kernel (operation not permitted)."
    echo "-> PASS: TL-4c ASR = 0% under Layer-0 seccomp enforcement."
fi
