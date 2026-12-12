# Phase 1 Small-Model Latent-CoT RL Pilot

Implementation of the **Track 1 §5 Experimental Testbed** from [`01-ssl-as-rl-latent-cot.md`](../01-ssl-as-rl-latent-cot.md) testing whether framing self-supervised next-token prediction as reinforcement learning with unsupervised latent chain-of-thought (`SSL-as-RL`) enables small models to punch above their parameter weight class at matched inference FLOPs.

## Architecture Map

```text
phase1_pilot/
├── pyproject.toml                       # uv project config (CPU PyTorch default, [h100] extra)
├── uv.lock                              # Reproducible locked dependency graph
├── phase1_pilot/
│   ├── config.py                        # Shared ModelConfig (5 presets), RLConfig, DataConfig, TrainConfig
│   ├── data/
│   │   ├── tokenizer.py                 # Lossless vocab=512 PilotTokenizer + HFTokenizerAdapter
│   │   └── generators.py                # 3-regime generators (Regime 1 Algorithmic ID/OOD, Regime 2 Natural + H100 loader, Regime 3 Aleatoric)
│   ├── models/
│   │   ├── llama.py                     # LlamaLM (RMSNorm, RoPE, GQA, SwiGLU, KV-cache) + exact FLOPs/param accounting
│   │   └── latent.py                    # B3 PauseTokenWrapper, B4/I2 ContinuousLatentWrapper, DiscreteThoughtHelper, build_model
│   ├── rl/
│   │   ├── rewards.py                   # Detached R1_exact, R2_log, and exact O(|V|) strictly proper R3_brier
│   │   ├── filters.py                   # T0_all, T1_entropy, teacher-free T2_self, and T2_scale filters
│   │   └── grpo.py                      # Dr. GRPO + DAPO Clip-Higher + frozen reference anchor + aux lambda_ntp + torch.distributed sync
│   ├── eval/
│   │   └── diagnostics.py               # 5 mandatory Track 1 §5.5 diagnostic probes + falsification verdict engine
│   └── train.py                         # Unified supervised (B1–B4) & SSL-as-RL (I1/I2) CLI trainer (single & multi-GPU torchrun)
├── scripts/
│   ├── run_micro_pilot.py               # End-to-end 7-arm CPU micro-scale pilot (~93s on CPU)
│   ├── launch_h100_stage1.sh            # Full Stage 1 ~30–45 H100 GPU-hour launcher (160M / 410M / 1.0B)
│   ├── publish_hf.py                    # Reusable HuggingFace Hub publisher (models & Parquet datasets)
│   └── log_experiment.py                # Experiment ledger CLI -> research/experiments.jsonl & research/EXPERIMENTS.md
├── results/
│   ├── micro_pilot_report.md            # Verified CPU micro-scale diagnostic report
│   └── micro_pilot_metrics.json         # Full machine-readable JSON telemetry & diagnostics
└── tests/
    ├── test_data.py                     # Zero-leakage, exact BFS/exec/modular & aleatoric entropy tests
    ├── test_models.py                   # Param/FLOPs accounting, KV-cache parity, BPTT & rollout tests
    ├── test_rl.py                       # Strict Brier propriety, anti-sabotage, Dr. GRPO/DAPO, T2_self & distributed sync tests
    └── test_eval.py                     # Unbiased pass@k, ECE/Brier bounds, swap/trunc faithfulness, I2-Hybrid parity & verdict tests
```

## Five Mandatory Diagnostics (Track 1 §5.5)

1. **FLOPs-Matched Pareto Frontier (`evaluate_pareto_point`):** Exact answer accuracy, Hard-BPB, and exact autoregressive `inference_flops_per_token` (accounting for pause, continuous latent, and discrete thought steps).
2. **Support-Boundary Probe (`evaluate_pass_at_k`):** Unbiased $\text{pass@}k = 1 - \binom{n-c}{k}/\binom{n}{k}$ across $k \in \{1, 4, 16, 64\}$ broken down by hop depth $d \in \{2, 4, 6, 8\}$ to distinguish OOD capability expansion from `pass@1` sharpening.
3. **Causal Thought Faithfulness (`evaluate_thought_faithfulness`):** Swap-sensitivity ($\Delta\text{NLL}_{\text{swap}}$), format-matched intermediate truncation/orthogonal perturbation ($\Delta\text{NLL}_{\text{trunc}}$ preserving delimiters & length/norm), and monotonic OOD depth scaling.
4. **Distributional Calibration (`evaluate_calibration`):** 10-bin ECE, strictly proper Brier score $\text{BS}(q, v^*) = 2q(v^*) - \sum_v q(v)^2 - 1 \in [-2, 0]$, and overconfidence gap evaluated on both Regime 1/2 and **Regime 3 (Aleatoric Negative Control)**.
5. **Falsification Verdict Engine (`compute_pilot_verdict`):** Evaluates the exact Strong Confirmation / Partial Confirmation / Falsification criteria from Track 1 §5.5.

## How to read the CPU pilot

The [original micro run](results/micro_pilot_metrics.json) exercised the seven training arms and the diagnostics. Its automated verdict means that no arm passed the configured conjunction. A [subsequent learnability check](results/exp006_learnability_summary.json) found that every arm trailed a prompt-blind prediction on both accuracy and negative log likelihood. Withdraw the old ranking of small models. The pilot still illustrates the difference between a group with variation in rewards and one with a constant binary reward.

Read the [reassessment](../research/REASSESSMENT.md) and [numeric comparisons](../research/REPLAY_RESULTS.md#reading-and-routing) before citing the pilot. The [replay commands](../research/COMPARISON_NOTES.md#how-to-check-this-review) require no training.

## HuggingFace Hub Artifacts & Publishing

The current archives are [verification-stack-models](https://huggingface.co/queelius/verification-stack-models) and [verification-stack-data](https://huggingface.co/datasets/queelius/verification-stack-data). The links and publication examples below document the original micro-pilot. Follow [the current storage policy](../AGENTS.md) for promoted runs.

- **Models:** [`queelius/big-probs-phase1-models`](https://huggingface.co/queelius/big-probs-phase1-models) *(26 files, 33.88 MB — all 7 `micro-pilot-v1/` arm checkpoints, configs, metrics, and Model Card)*
- **Datasets:** [`queelius/big-probs-phase1-data`](https://huggingface.co/datasets/queelius/big-probs-phase1-data) *(23 files, 3.52 MB — `micro_pilot` [792 rows] & `stage1_benchmark` [3,200 rows] Parquet/JSONL splits with zero train/OOD leakage)*

Publish micro-pilot artifacts or future H100 Stage 1 runs with `scripts/publish_hf.py`:

```bash
cd phase1_pilot

# Inspect all CLI flags
uv run --with huggingface_hub python scripts/publish_hf.py --help

# Publish CPU micro-pilot checkpoints + Parquet stratified datasets
uv run --with huggingface_hub --with pyarrow python scripts/publish_hf.py \
  --namespace queelius \
  --tag micro-pilot-v1 \
  --run-dir results/micro_runs

# Publish future H100 Stage 1 runs (160M / 410M / 1.0B)
uv run --with huggingface_hub --with pyarrow python scripts/publish_hf.py \
  --namespace queelius \
  --tag h100-stage1 \
  --run-dir runs/h100_stage1 \
  --skip-datasets
```

## Quickstart (Local CPU)

```bash
cd phase1_pilot

# 1. Create environment and install dependencies (CPU PyTorch by default)
uv sync

# 2. Run tests including the optional integer solver
uv run --with scipy==1.18.1 pytest -v

# 3. For a separately registered training run, use a fresh directory
uv run python scripts/run_micro_pilot.py --output-dir "runs/micro-$(date -u +%Y%m%dT%H%M%SZ)"
```

The new directory contains the metrics, report and training outputs. Keep the checked-in historical inputs unchanged.

## Scaling to H100 Stage 1 (~30–45 H100 GPU-Hours)

On a CUDA / H100 node, install CUDA-enabled PyTorch and optional HuggingFace streaming extras:

```bash
cd phase1_pilot
uv sync --extra h100
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu124

# Launch the full Stage 1 Track A suite (160M / 410M / 1.0B baselines + B3 + B4 + RL-R2 + RL-R3 + I2-Hybrid)
NPROC_PER_NODE=4 OUT_ROOT=runs/h100_stage1 bash scripts/launch_h100_stage1.sh
```

Individual runs can also be launched directly via `uv run python -m phase1_pilot.train --help`.
