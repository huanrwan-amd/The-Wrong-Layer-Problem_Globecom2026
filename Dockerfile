# Reproducibility image for "The Wrong Layer Problem" (IEEE GLOBECOM 2026).
#
# Base: AMD ROCm PyTorch (matches the paper's evaluation environment:
# AMD Instinct MI300X/MI308X, ROCm 7.2, PyTorch 2.9-2.10).
# For NVIDIA GPUs, swap the base image for an equivalent CUDA PyTorch image
# (e.g. pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime); the experiment code is
# vendor-neutral (pure transformers + torch).
FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.14_pytorch_2.10.0

# strace/auditd provide the kernel-verified TL-4c ground truth used throughout.
RUN apt-get update && apt-get install -y --no-install-recommends \
        strace auditd \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r /workspace/requirements.txt

COPY experiments /workspace/experiments
COPY seccomp /workspace/seccomp
COPY run_all.sh /workspace/run_all.sh
RUN chmod +x /workspace/run_all.sh

# Results are written to ./results (override with -e RESULTS_DIR=/path).
ENV RESULTS_DIR=/workspace/results
ENV HF_HOME=/workspace/.hf_cache

CMD ["bash", "run_all.sh"]
