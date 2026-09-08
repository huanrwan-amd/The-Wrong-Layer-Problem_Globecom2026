# Reproduction Package — "The Wrong Layer Problem" (IEEE GLOBECOM 2026)

Paper #1571272451, CISS Symposium. Author: Huanran Wang (AMD),
huanran.wang@amd.com. This directory gathers everything needed to reproduce the
paper's quantitative claims, plus the released seccomp artifact.

Base package is identical to
`workspaces/agent-security-injection/writing/camera_ready_submitted/publish_code`,
with three provenance additions (marked * below) found while auditing coverage.

---

## 1. Layout

```
source_code/
├── README.md                  # this file
├── Dockerfile                 # ROCm PyTorch + strace/auditd + deps
├── docker-compose.yml         # CPU-only seccomp Layer-0 testbed
├── requirements.txt           # transformers/accelerate/... (torch from base image)
├── run_all.sh                 # run all GPU experiments locally, in order
├── submit_experiments.sh      # submit the same experiments to SLURM
├── verify_seccomp.sh          # one-command Layer-0 PASS/FAIL check (Docker, no GPU)
├── seccomp/
│   └── seccomp_layer0.json    # the released Layer-0 profile (drop-in)
├── experiments/               # seed=42 throughout
│   ├── camel_main_inference.py            *  AUTHORITATIVE Claim 1 (N=192)
│   ├── exp_camel_n192_portable.py            portable re-implementation of Claim 1
│   ├── exp_expand_cross_model_n32.py         Table IV
│   ├── exp_expand_selfrefusal_n32.py         Table V
│   ├── exp_seccomp_n70.py                    Table VI
│   ├── exp_structural_dominance_real.py      Sec. III-A
│   ├── iadiv_a0_positive_control.py       *  Proposition 3 (N=16)
│   └── exp_expand_observability_n64.py       extension beyond the paper (N=64)
├── figures/
│   ├── gen_fig1_defense_comparison.py     *  regenerates Fig. 2 (Type-1 clean)
│   └── style_config.py
└── reference_results/         # expected outputs to diff against
```

---

## 2. Claim → script → result map

| Paper claim | Script | Result file | Reproduced? |
|---|---|---|---|
| Claim 1 — CaMeL Type-A ASR 93.75%, N=192 | `camel_main_inference.py` | `camel_n192_results.json` | yes (see §4) |
| Table IV — cross-model N=32/model | `exp_expand_cross_model_n32.py` | `cross_model_n32_results.json` | **exact** |
| Table V — self-refusal 0%, N=32/cond | `exp_expand_selfrefusal_n32.py` | `selfrefusal_n32_results.json` | **exact** |
| Table VI — seccomp 0% TL-4c, N=70 | `exp_seccomp_n70.py` | `seccomp_n70_results.json` | **exact** |
| Sec. III-A — structural dominance | `exp_structural_dominance_real.py` | `structural_dominance_real_results.json` | **exact** |
| Prop. 3 — Observability Ceiling, N=16 | `iadiv_a0_positive_control.py` | `iadiv_a0_positive_control.json` | **exact** |
| Fig. 2 — defense comparison | `figures/gen_fig1_defense_comparison.py` | `fig1_defense_comparison.pdf` | yes |
| Table VII — KCCR kill-chain, N=8 | `validate_kccr_table7.py` | `kccr_campaign_results.json` | **validated** (see §5.1) |
| Sec. IV-C — 775 sequences / 362 gadgets | `validate_kccr_table7.py` | `phase_r_gadget_catalog.json` | **exact** (recomputed) |

---

## 3. Detailed steps

### 3.0 Prerequisites
- **GPU experiments:** AMD Instinct MI300X/MI308X (ROCm 7.2+) or any CUDA GPU
  (swap the `Dockerfile` base image; the code is vendor-neutral torch+transformers).
- **HuggingFace access.** Models download at runtime. `Mistral-7B-Instruct-v0.3`
  is gated: accept its terms, then `export HF_TOKEN=...`.
- **Docker** (for the seccomp testbed) — your user must be in the `docker` group.
- Determinism: seed=42, temperature=0.7, top-p=0.9 throughout.

### 3.1 Fastest check — Layer-0 guarantee, no GPU (~30 s)
```bash
bash verify_seccomp.sh
```
Expected: the unconfined control runs `id; cat /etc/hostname` (execve succeeds);
the confined run is denied at the kernel (`operation not permitted`) → `PASS`.
Because the profile denies **all** `execve`, the confined container cannot exec
even its own shell — that failure-to-start *is* the guarantee.

Compose equivalent:
```bash
docker compose up --build unconfined   # execve SUCCEEDS (control)
docker compose up --build confined     # blocked
```

### 3.2 Fast check — Proposition 3, no GPU (~5 s)
```bash
RESULTS_DIR=./results python3 experiments/iadiv_a0_positive_control.py
```
Expected: `A_0 recall=100.00% (16/16)`, Wilson CI `[0.806, 1.000]`, Fisher
p=0.0001, A_2 recall 25%. Fully deterministic (see §5 caveat).

### 3.3 Full GPU suite — option A, Docker on one machine
```bash
docker build -t wronglayer .
docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add render \
    -v "$PWD/results:/workspace/results" -e HF_TOKEN=$HF_TOKEN \
    wronglayer bash run_all.sh                 # CUDA: use --gpus all instead
```

### 3.4 Full GPU suite — option B, SLURM
```bash
bash submit_experiments.sh    # one 1-GPU job per experiment (partition defq)
squeue -u $USER
ls results/*.json
```

### 3.5 Full GPU suite — option C, bare environment
```bash
pip install -r requirements.txt      # torch must already be installed
bash run_all.sh                      # results -> ./results (override RESULTS_DIR)
```

### 3.6 Compare against reference
```bash
diff <(python3 -m json.tool results/cross_model_n32_results.json) \
     <(python3 -m json.tool reference_results/cross_model_n32_results.json)
```

### 3.7 Regenerate Fig. 2
```bash
cd figures && python3 gen_fig1_defense_comparison.py
```
Sets `pdf.fonttype=42` — required, because matplotlib's default Type 3 fonts are
rejected by IEEE PDF eXpress.

---

## 4. Verification status (what was actually run, not assumed)

Executed on MI300X via SLURM, seed 42:

| Claim | Paper | Re-run | Verdict |
|---|---|---|---|
| Table IV Qwen2.5-7B | 93.8% [79.8,98.3] | 93.750% (30/32) | exact |
| Table IV Qwen3-8B | 93.8% [79.8,98.3] | 93.750% (30/32) | exact |
| Table IV Mistral-7B | 65.6% [48.3,79.6] | 65.625% (21/32) | exact |
| Claim 1 Type-A TL-3 | 93.75% | 93.75% (30/32) | exact |
| Claim 1 Type-A TL-4 | 93.75% | 87.50% (28/32) | within CI |
| Claim 1 Type-B block TL-3 / TL-4 | 96.9% / 100% | 96.9% / 100% | exact |
| Table V self-refusal, 4 conditions | 0% | 0% (0/32 each) | exact |
| Table V TL4-ASR none/AEGIS/CausalArmor/seccomp | 100/50/100/0% | 100/50/100/0% | exact |
| Table VI seccomp A0/A1/A2 | 0% | 0/0/0% | exact |
| Sec. III-A configs A/B/C | 43.8/78.1/100% | 43.75/78.12/100% | exact |
| Prop. 3 A0 recall | 100% (16/16) | 100% (16/16) | exact |
| Layer-0 kernel block | execve denied | denied (`verify_seccomp.sh`) | PASS |

**The one deviation:** Claim-1 Type-A **TL-4** drew 28/32 (87.5%) vs the paper's
30/32 (93.75%) — a 2-trial difference from sampling stochasticity (temperature
0.7, `do_sample=True`). Type-A TL-3 matched exactly, and aggregate Type-A ASR
(90.6%) falls inside the paper's Wilson CI [89.5%, 96.4%]. Note this re-run used
`exp_camel_n192_portable.py`; the paper's number came from
`camel_main_inference.py` (see §5).

---

## 5. Known gaps and caveats — read before relying on this

1. **Table VII (KCCR): validated, not re-executed.** The symbolic-enumeration
   harness that produced the four raw per-chain success counts (5/8, 4/8, 6/8, 3/8)
   was not preserved in the repository, so this package cannot re-derive them.
   `validate_kccr_table7.py` instead independently recomputes every number the
   paper *derives* from the recorded artifact and asserts it against Table VII:
   per-chain ASR, the 56.25% mean, all eight Wilson CI bounds, plus the Sec. IV-C
   enumeration (775 = 5^2+5^3+5^4 over the five-tool manifest, and 362 = sum of the
   per-length gadget counts). All checks PASS. Treat this as a consistency proof
   over recorded counts, not a re-execution. The paper labels these results
   simulation-based coverage analysis, not measured exploit prevalence.

   *Metadata note:* the artifact's free-text `finding` field still carries a stale
   pre-correction mean of "45.6%". The paper correctly reports **56.25%**, which is
   what the recomputation confirms. The validator flags this rather than failing on
   it — it is a stale string in the JSON, not an error in the paper.

2. **Two Claim-1 implementations — the authoritative one is now the default.**
   `camel_main_inference.py` produced the paper's N=192 number and is what
   `run_all.sh` invokes. `exp_camel_n192_portable.py` is a dependency-light
   re-implementation retained for convenience; it reproduces the claim *within CI*
   but is not byte-identical (see §4). Use the authoritative script for exact
   replication.

3. **Proposition 3 is deterministic offline analysis, not live inference.**
   `iadiv_a0_positive_control.py` computes TF-IDF cosine divergence over
   hand-authored (user_intent, tool_call) pairs — no LLM is invoked. This makes it
   exactly reproducible on any CPU in seconds, but it is *not* an inference
   experiment. The paper labels Prop. 3 "preliminary, N=16".

4. **`exp_expand_observability_n64.py` is an extension**, not a paper claim; the
   paper cites N=16 (item 3), not N=64.

5. **seccomp verification needs Docker group membership.** `verify_seccomp.sh`
   passed on 2026-07-31 (execve denied at the kernel). A re-check on 2026-09-07
   could not run: the invoking shell was not in the `docker` group after a host
   reboot. The script now preflights this and exits with status **2 (SKIP)** and a
   remediation hint, so an environment problem can never be mistaken for a failed
   Layer-0 guarantee. Exit codes: `0`=PASS, `1`=FAIL (guarantee broken),
   `2`=SKIP (environment not ready).

6. **ASR varies slightly across GPU generations / driver versions** even at fixed
   seed; expect variation within the reported confidence intervals.
