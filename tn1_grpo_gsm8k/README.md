# TN1: Small-Scale GRPO Reproduction Inspired by DeepSeek-R1 on GSM8K

## 1. Overview

Experiment **TN1** is a small-scale reinforcement learning reproduction inspired by *"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"*. The objective is to investigate whether **Group Relative Policy Optimization (GRPO)**, paired with pure rule-based accuracy and format rewards and **no supervised fine-tuning (SFT) warm-up**, can elicit structured `<think>...</think><answer>...</answer>` mathematical reasoning behavior in a compact base language model (`Qwen/Qwen2.5-1.5B`) on **GSM8K** under single-GPU (`NVIDIA Tesla T4`) resource constraints.

For the full record of experimental scope, methodological differences from the original DeepSeek-R1 system, and interpretive constraints, see [EXPERIMENT_LIMITATIONS.md](EXPERIMENT_LIMITATIONS.md).

---

## 2. Research Setup

### Core Configuration

All training and data settings are defined through the hierarchical YAML configuration in [`configs/base.yaml`](configs/base.yaml) and [`configs/main.yaml`](configs/main.yaml), and executed in [`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb).

| Component | Configuration / Observed Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B` (no SFT warm-up) |
| Planned control model | `Qwen/Qwen2.5-1.5B-Instruct` (defined in `configs/ablations.yaml`; not executed) |
| Training algorithm | GRPO (`loss_type: "grpo"`, `beta = 0.001`) |
| Quantization | 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `compute_dtype=float16`, `fp16=True`) |
| Fine-tuning method | QLoRA / LoRA (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"`, `target_modules = "all-linear"`) |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | `18,464,768` / `1,562,179,072` (`1.1820%` as reported by `peft`) |
| Group & batch setup | `num_generations = 8`, `generation_batch_size = 8`, `per_device_train_batch_size = 1`, `gradient_accumulation_steps = 8` |
| Optimization | `max_steps = 300`, `learning_rate = 2e-5`, `lr_scheduler_type = "cosine"`, `warmup_steps = 15`, `optim = "paged_adamw_8bit"`, `weight_decay = 0.0`, `max_grad_norm = 1.0`, `gradient_checkpointing = True` |
| Sampling (training) | `temperature = 1.0`, `top_p = 1.0` |
| Sequence limits | `max_prompt_length = 512` (preprocessing limit; observed train max = `299` tokens), `max_completion_length = 512` |
| Random seed | `42` (`deterministic = False`) |
| Dataset | `openai/gsm8k` (`main`, Hub revision `740312add88f781978c0658806c59bc2815b9866`, MIT license) |
| Dataset splits | `7,273` RL train / `200` validation (carved from official `train` of `7,473` with `seed = 42`) / `1,319` official test (untouched) |
| Hardware & training time | Single NVIDIA Tesla T4 (`14.56 GB` VRAM, compute capability `7.5`); `300` steps in `10,694.85 s` (~`2.97` hours, `0.0412` epochs) |

### Prompt & Rule-Based Reward Design

Prompts follow the `r1_zero_math` template in [`src/prompts/r1_zero.py`](src/prompts/r1_zero.py) (`prefill_think=False`, zero-shot, no few-shot examples, and no solution leakage).

The GRPO reward in [`src/rewards/rules.py`](src/rewards/rules.py) and [`src/rewards/trl_interface.py`](src/rewards/trl_interface.py) combines two rule-based signals:

$$
R = 1.0 \cdot R_{\text{accuracy}} + 0.2 \cdot R_{\text{format}}
$$

- **Accuracy reward** ($R_{\text{accuracy}} \in \{0.0, 1.0\}$): Computed strictly by extracting text inside `<answer>...</answer>` (`extract_strict_answer`), normalizing numeric strings (`normalize_numeric_answer`), and comparing against normalized ground truth. Missing, duplicated, or malformed `<answer>` tags receive `0.0` without falling back to numbers in reasoning text.
- **Format reward** ($R_{\text{format}} \in \{0.0, 1.0\}$): Assigned `1.0` only when the completion strictly matches `<think>...</think>\s*<answer>...</answer>` with non-empty reasoning and answer bodies and no duplicate tags (`check_format_compliance`).
- **Diagnostics:** Six batch-level diagnostics (`mean_accuracy_reward`, `mean_format_reward`, `mean_combined_reward`, `group_reward_std`, `zero_std_group_fraction`, `valid_format_completion_rate`) are computed in [`src/rewards/diagnostics.py`](src/rewards/diagnostics.py) and forwarded to TRL logging via `LoggedTRLCombinedReward` in [`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb) (Cell 15). Zero-variance reward groups are never artificially perturbed (`modify_zero_advantage_rewards: false`).

---

## 3. Methodology

The experiment follows a five-stage workflow:

1. **Environment & Feasibility Pilot** ([`notebooks/P0P1.ipynb`](notebooks/P0P1.ipynb), [`notebooks/P3_GRPO_Pilot.ipynb`](notebooks/P3_GRPO_Pilot.ipynb), [`configs/pilot.yaml`](configs/pilot.yaml)):
   Verified CUDA/Tesla T4 compatibility, `bitsandbytes` 4-bit NF4 execution, `trl.GRPOConfig` parameter mapping via [`src/training/grpo_config_adapter.py`](src/training/grpo_config_adapter.py), and a 20-step pilot run to confirm VRAM budget and checkpointing.
2. **Dataset Preparation** ([`notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb`](notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb), [`src/data/gsm8k.py`](src/data/gsm8k.py)):
   Loaded `openai/gsm8k` (`main`), validated `####` ground-truth delimiters, formatted prompts with `r1_zero_math`, deterministically carved `200` validation examples from the `7,473`-sample official `train` split (`random.Random(42)`), and verified zero sample-ID overlap across `train` (`7,273`), `validation` (`200`), and official `test` (`1,319`).
3. **Baseline Evaluation** ([`notebooks/P3_5_Baseline_Evaluation.ipynb`](notebooks/P3_5_Baseline_Evaluation.ipynb)):
   Evaluated the unadapted 4-bit NF4 `Qwen/Qwen2.5-1.5B` base model on the `200`-question validation set using `Pass@8` (`8` completions per question = `1,600` total completions; `do_sample=True`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `max_new_tokens=512`, per-question seed `42 + source_index`; runtime `5,719.19 s` / ~`1.59` hours).
4. **Main GRPO Training** ([`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb), [`configs/main.yaml`](configs/main.yaml)):
   Trained a fresh QLoRA adapter on `Qwen/Qwen2.5-1.5B` for `300` GRPO steps (`save_steps=25`, `logging_steps=5`), recording `60` metric logging intervals (`step 5` to `step 300`) and saving the final adapter (`final_adapter/`) and trainer state.
5. **Post-Training Evaluation** ([`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb)):
   Loaded 4-bit NF4 `Qwen/Qwen2.5-1.5B` with the trained LoRA adapter (`is_trainable=False`) and evaluated:
   - **Validation split (`Pass@8`):** `200` questions × `8` completions (`1,600` completions) under the same generation protocol as baseline (runtime `4,475.35 s` / ~`1.24` hours), followed by a format-compliance audit in Cell 11.
   - **Official GSM8K test split (`Pass@1`):** `1,319` questions × `1` completion using `do_sample=True`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `max_new_tokens=512`, and per-question seed `42 + source_index` (see [Known Issues & Limitations](#10-known-issues--limitations) regarding decoding config vs. actual run).

During evaluation, both **strict** (`extract_strict_answer`, requiring `<answer>...</answer>`) and **lenient** (`extract_lenient_answer`, falling back to `\boxed{...}`, `#### ...`, or the last numeric token) answer extraction modes are reported for diagnostic transparency.

---

## 4. Project Structure

```text
tn1_grpo_gsm8k/
├── EXPERIMENT_LIMITATIONS.md          # Scope, paper differences, and interpretive limitations
├── README.md                          # This documentation
├── configs/
│   ├── base.yaml                      # Base GRPO, QLoRA, reward, and evaluation config
│   ├── main.yaml                      # 300-step main run config (inherits base.yaml)
│   ├── pilot.yaml                     # 20-step T4 feasibility pilot config (inherits base.yaml)
│   └── ablations.yaml                 # Planned ablation presets (not executed)
├── data/
│   └── processed/
│       ├── gsm8k_train.jsonl          # 7,273 RL training records
│       ├── gsm8k_validation.jsonl     # 200 validation records (seed=42 from official train)
│       └── gsm8k_test.jsonl           # 1,319 official GSM8K test records
├── notebooks/
│   ├── P0P1.ipynb                     # Hardware, package, and TRL GRPO API compatibility audit
│   ├── P2_5_GSM8K_Dataset_Preparation.ipynb  # GSM8K preprocessing & Hub revision verification
│   ├── P3_GRPO_Pilot.ipynb            # 20-step T4 VRAM and throughput pilot
│   ├── P3_5_Baseline_Evaluation.ipynb # Baseline Qwen2.5-1.5B validation evaluation (Pass@8)
│   ├── P3_6_Main_GRPO_Training.ipynb  # Main 300-step GRPO training & training diagnostics
│   └── P3_7_Post_Training_Evaluation.ipynb   # Post-training validation & official test evaluation
├── src/
│   ├── data/                          # gsm8k.py, math500.py (splitters, validators, schemas)
│   ├── evaluation/                    # __init__.py placeholder (eval loops live in notebooks)
│   ├── models/                        # __init__.py placeholder (model loading lives in notebooks)
│   ├── prompts/                       # r1_zero.py (R1-Zero prompt builder & length checker)
│   ├── rewards/                       # parsing.py, rules.py, diagnostics.py, trl_interface.py
│   ├── training/                      # grpo_config_adapter.py (TRL version-safe config adapter)
│   └── utils/                         # config.py, environment.py, paths.py, run_io.py, seed.py
└── outputs/
    ├── checkpoints/main_grpo_300steps/
    │   ├── training_summary.json      # High-level run metadata & hyperparameters
    │   ├── trainer_state.json         # Full Hugging Face Trainer state & log_history
    │   ├── training_log_history.json  # Exported log_history (61 entries)
    │   ├── reward_diagnostics_audit.json # Per-step series for the 6 custom reward diagnostics
    │   └── final_adapter/
    │       └── adapter_config.json    # PEFT LoRA config (weights stored externally)
    ├── evaluations/
    │   ├── baseline/                  # gsm8k_validation_generations.jsonl & _summary.json
    │   └── post_training/             # validation & test *_generations.jsonl & *_summary.json
    └── figures/
        ├── main_grpo_training/        # 5 training dashboards + main_grpo_training_logs.csv
        │   └── completion_analysis/   # 4 completion-level plots + CSV/JSON summaries
        └── post_training_evaluation/  # 6 evaluation plots + evaluation_metrics.csv
```

> **Note:** [`src/models/__init__.py`](src/models/__init__.py) and [`src/evaluation/__init__.py`](src/evaluation/__init__.py) are placeholder stubs; actual 4-bit model loading, QLoRA setup, and evaluation loops are implemented directly in the notebooks.

---

## 5. Environment & Dependencies

The following runtime and package versions were verified from notebook execution outputs in [`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb), [`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb), and [`notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb`](notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb) (no `requirements.txt` file is included in this directory):

- **Environment:** Google Colab, NVIDIA Tesla T4 (`14.56 GB` VRAM, CUDA compute capability `(7, 5)`), Python `3.13.18` (confirmed in `P0P1.ipynb`, `P2_5_GSM8K_Dataset_Preparation.ipynb`, `P3_GRPO_Pilot.ipynb`, and `P3_7_Post_Training_Evaluation.ipynb`; `python3.13` paths observed in `P3_6_Main_GRPO_Training.ipynb`)
- **Verified core libraries:**
  - `torch==2.14.1+cu130`
  - `transformers==5.24.1`
  - `trl==1.20.0`
  - `peft==0.22.0`
  - `accelerate==1.16.0`
  - `bitsandbytes==0.50.2`
  - `datasets==5.0.1`
  - `safetensors==0.8.0` (verified in `P3_7_Post_Training_Evaluation.ipynb`)
- **Additional libraries imported in `src/` and analysis cells:** `PyYAML`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `psutil`, `huggingface_hub` (exact minor versions were not printed in notebook outputs). Note that `pd.read_parquet()` calls in completion analysis require a Parquet backend such as `pyarrow` or `fastparquet` (installed backend version was not logged).

---

## 6. Experimental Results

### 6.1. Training Dynamics (300 GRPO Steps)

Recorded in [`outputs/checkpoints/main_grpo_300steps/training_summary.json`](outputs/checkpoints/main_grpo_300steps/training_summary.json), [`trainer_state.json`](outputs/checkpoints/main_grpo_300steps/trainer_state.json), and [`reward_diagnostics_audit.json`](outputs/checkpoints/main_grpo_300steps/reward_diagnostics_audit.json):

| Metric | Step 5 | Step 300 | Range / Final Summary |
| --- | ---: | ---: | --- |
| `mean_accuracy_reward` | `0.0250` | `0.7000` | min `0.0250`, max `1.0000` |
| `mean_format_reward` | `0.0750` | `1.0000` | min `0.0750`, max `1.0000` |
| `mean_combined_reward` | `0.0400` | `0.9000` | min `0.0400`, max `1.2000` |
| `valid_format_completion_rate` | `7.50%` | `100.00%` | min `7.50%`, max `100.00%` |
| `group_reward_std` | `0.0829` | `0.1000` | min `0.0000`, max `0.5060` |
| `zero_std_group_fraction` | `0.6000` | `0.8000` | min `0.0000`, max `1.0000` |
| `kl` | `7.53e-6` | `0.0718` | min `7.53e-6`, max `0.6493` |
| `entropy` | `1.2054` | `0.2107` | min `0.1253`, max `1.2054` |
| `completions/mean_length` | `356.33` | `153.43` | min `109.48`, max `356.33` tokens |
| `completions/clipped_ratio` | `37.50%` | `0.00%` | min `0.00%`, max `37.50%` |
| Total training runtime | — | `10,694.85 s` | ~`2.97` hours (`0.0412` epochs, `732,287` tokens, `train_loss = 8.73e-5`) |

### 6.2. Validation Set (`200` Questions × `8` Completions = `1,600` Completions, `Pass@8`)

Sources: [`outputs/evaluations/baseline/gsm8k_validation_summary.json`](outputs/evaluations/baseline/gsm8k_validation_summary.json) and [`outputs/evaluations/post_training/gsm8k_validation_summary.json`](outputs/evaluations/post_training/gsm8k_validation_summary.json).

| Metric | Baseline (`Qwen2.5-1.5B`) | Post-Training (`GRPO 300 steps`) |
| --- | ---: | ---: |
| Strict `Pass@8` | `31.00%` | `93.00%` |
| Lenient `Pass@8` | `70.00%` | `93.50%` |
| Strict completion accuracy | `5.06%` | `67.06%` |
| Lenient completion accuracy | `20.31%` | `67.19%` |
| Format compliance | `11.75%` | `99.06%`<sup>*</sup> |
| Think block rate | `26.00%` | `99.31%` |
| Mean completion tokens | `293.65` | `154.56` |
| Max-length completion rate (`≥ 512` tokens) | `20.88%` | `0.63%` |

<sup>*</sup> *Recomputed in Cell 11 of `P3_7_Post_Training_Evaluation.ipynb` (`1,585 / 1,600`); see [Known Issues & Limitations](#10-known-issues--limitations) for the `format_valid` bug in the raw validation JSONL.*

### 6.3. Official GSM8K Test Set (`1,319` Questions × `1` Completion, `Pass@1`)

Source: [`outputs/evaluations/post_training/gsm8k_test_summary.json`](outputs/evaluations/post_training/gsm8k_test_summary.json) (post-training only).

| Metric | Post-Training Result |
| --- | ---: |
| Questions evaluated | `1,319` |
| Strict `Pass@1` | `55.12%` |
| Lenient `Pass@1` | `55.27%` |
| Format compliance | `98.33%` |
| Think block rate | `98.86%` |
| Mean completion tokens | `155.41` |
| Max-length completion rate (`≥ 512` tokens) | `0.61%` |

> **Important methodological notes:**
>
> - **No baseline official-test evaluation was conducted.** Consequently, no post-RL accuracy improvement on the official GSM8K test set can be claimed.
> - **Validation (`Pass@8`, 200 questions) and Official Test (`Pass@1`, 1,319 questions) are not directly comparable** because they differ in split role, sample size, and number of completions per prompt (`8` vs. `1`).
> - **Rounding:** Percentages in the evaluation tables are rounded to two decimal places (standard half-up) from the raw summary JSON metrics.

---

## 7. Visualizations

### 7.1. Training Dynamics (`outputs/figures/main_grpo_training/`)

![Reward and Format Analysis](outputs/figures/main_grpo_training/01_reward_and_format.png)
![Optimization and Stability](outputs/figures/main_grpo_training/02_optimization_stability.png)
![Generation Behavior](outputs/figures/main_grpo_training/03_generation_behavior.png)

- [01_reward_and_format.png](outputs/figures/main_grpo_training/01_reward_and_format.png) — Accuracy, format, combined reward, group reward std, and zero-std group fraction.
- [02_optimization_stability.png](outputs/figures/main_grpo_training/02_optimization_stability.png) — Loss, gradient norm, KL divergence, and policy entropy.
- [03_generation_behavior.png](outputs/figures/main_grpo_training/03_generation_behavior.png) — Mean/min/max completion lengths and clipping ratio.
- [04_policy_diagnostics.png](outputs/figures/main_grpo_training/04_policy_diagnostics.png) — PPO/GRPO clip ratios, reward mean/std, and cumulative token count.
- [05_runtime_and_learning_rate.png](outputs/figures/main_grpo_training/05_runtime_and_learning_rate.png) — Cosine learning rate schedule, step time, and epoch progress.
- Source log table: [main_grpo_training_logs.csv](outputs/figures/main_grpo_training/main_grpo_training_logs.csv).

### 7.2. Training Completion Analysis (`outputs/figures/main_grpo_training/completion_analysis/`)

![Completion Reward and Advantage](outputs/figures/main_grpo_training/completion_analysis/06_completion_reward_advantage.png)

- [06_completion_reward_advantage.png](outputs/figures/main_grpo_training/completion_analysis/06_completion_reward_advantage.png) — Combined reward and advantage distributions across `480` logged training completions.
- [07_completion_format_length.png](outputs/figures/main_grpo_training/completion_analysis/07_completion_format_length.png) — Format compliance, word lengths (`<think>` vs. `<answer>`), and length-vs-reward scatter.
- [08_early_middle_late_comparison.png](outputs/figures/main_grpo_training/completion_analysis/08_early_middle_late_comparison.png) — Completion word-length histograms at steps `5`, `150`, and `300`.
- [09_format_by_reward.png](outputs/figures/main_grpo_training/completion_analysis/09_format_by_reward.png) — Strict format compliance grouped by combined reward value.
- Supporting data: [all_completion_analysis.csv](outputs/figures/main_grpo_training/completion_analysis/all_completion_analysis.csv), [completion_metrics_by_step.csv](outputs/figures/main_grpo_training/completion_analysis/completion_metrics_by_step.csv), [representative_completion_examples.csv](outputs/figures/main_grpo_training/completion_analysis/representative_completion_examples.csv), [completion_analysis_summary.json](outputs/figures/main_grpo_training/completion_analysis/completion_analysis_summary.json).

### 7.3. Post-Training Evaluation (`outputs/figures/post_training_evaluation/`)

![Validation Completion Accuracy](outputs/figures/post_training_evaluation/01_validation_completion_accuracy.png)
![Validation Pass@8](outputs/figures/post_training_evaluation/02_validation_pass_at_8.png)
![Official Test Accuracy](outputs/figures/post_training_evaluation/05_official_test_accuracy.png)

- [01_validation_completion_accuracy.png](outputs/figures/post_training_evaluation/01_validation_completion_accuracy.png) — Baseline vs. post-training strict and lenient completion accuracy on validation.
- [02_validation_pass_at_8.png](outputs/figures/post_training_evaluation/02_validation_pass_at_8.png) — Baseline vs. post-training `Pass@8` on validation.
- [03_validation_format_compliance.png](outputs/figures/post_training_evaluation/03_validation_format_compliance.png) — Baseline vs. post-training format compliance and `<think>` block rate on validation.
- [04_validation_generation_behavior.png](outputs/figures/post_training_evaluation/04_validation_generation_behavior.png) — Mean completion tokens and max-length rate on validation.
- [05_official_test_accuracy.png](outputs/figures/post_training_evaluation/05_official_test_accuracy.png) — Post-training strict and lenient `Pass@1` on the `1,319` official test questions.
- [06_official_test_output_behavior.png](outputs/figures/post_training_evaluation/06_official_test_output_behavior.png) — Official test format compliance, think-block rate, mean tokens, and max-length rate.
- Summary metrics CSV: [evaluation_metrics.csv](outputs/figures/post_training_evaluation/evaluation_metrics.csv).

---

## 8. Reproducibility

### Dataset & Config Verification

Pre-processed splits are already committed under `data/processed/`. Because `scripts/prepare_data.py` is not included in this repository, you can validate the configuration and regenerate the exact deterministic splits directly from `src/` (with `tn1_grpo_gsm8k/` as the working directory):

```python
from src.utils.config import load_config
from src.data.gsm8k import load_hf_tokenizer, prepare_gsm8k_splits

cfg = load_config("configs/base.yaml")
tokenizer = load_hf_tokenizer(cfg["model"]["name"], trust_remote_code=False)
result = prepare_gsm8k_splits(cfg, tokenizer=tokenizer, tokenizer_name=cfg["model"]["name"])
print(result["manifest"]["final_split_counts"])
```

> **Notes on regenerating splits:**
>
> - Running `prepare_gsm8k_splits()` overwrites `data/processed/gsm8k_*.jsonl` and creates manifest/statistics JSON files under `data/manifests/`.
> - `load_hf_gsm8k()` downloads `openai/gsm8k` from Hugging Face Hub without pinning a revision SHA; exact reproduction requires the verified Hub revision listed in Section 2 (`740312add88f781978c0658806c59bc2815b9866`).

### Notebook Execution Order

1. [`notebooks/P0P1.ipynb`](notebooks/P0P1.ipynb) — Hardware and TRL/bitsandbytes compatibility check.
2. [`notebooks/P3_GRPO_Pilot.ipynb`](notebooks/P3_GRPO_Pilot.ipynb) — 20-step T4 VRAM and throughput pilot (`configs/pilot.yaml`).
3. [`notebooks/P3_5_Baseline_Evaluation.ipynb`](notebooks/P3_5_Baseline_Evaluation.ipynb) — Baseline validation evaluation (`Pass@8`).
4. [`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb) — 300-step GRPO training (`configs/main.yaml`).
5. [`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb) — Post-training validation (`Pass@8`) and official test (`Pass@1`) evaluation.

> **Before running notebooks:** Replace the hardcoded `PROJECT_ROOT = Path("/content/drive/MyDrive/AI_Research/deepseek-r1-reproduction")` (and remove/skip `google.colab.drive.mount`) to point to your local `tn1_grpo_gsm8k/` directory.

### Auditing Post-Training Validation Format Compliance

Because the raw `format_valid` field in [`outputs/evaluations/post_training/gsm8k_validation_generations.jsonl`](outputs/evaluations/post_training/gsm8k_validation_generations.jsonl) is affected by a tag-argument bug (see Section 10), recompute it from `"text"` as follows:

```python
import json
from src.rewards.rules import check_format_compliance

with open("outputs/evaluations/post_training/gsm8k_validation_generations.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

texts = [c["text"] for r in records for c in r["completions"]]
valid = sum(
    check_format_compliance(t, think_tag="think", answer_tag="answer", prefill_think=False)
    for t in texts
)
print(f"Valid format: {valid}/{len(texts)} ({valid / len(texts):.4%})")
```

---

## 9. Model Adapter

The PEFT configuration is tracked in [`outputs/checkpoints/main_grpo_300steps/final_adapter/adapter_config.json`](outputs/checkpoints/main_grpo_300steps/final_adapter/adapter_config.json) (`base_model_name_or_path: "Qwen/Qwen2.5-1.5B"`, LoRA `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `peft_version = "0.22.0"`).

The trained adapter weights file (`adapter_model.safetensors`, `73,911,112` bytes / ~`70.49 MiB`) is **stored externally** outside this Git repository. **No external download URL has been published yet.**

Once you obtain `adapter_model.safetensors` and place it alongside `adapter_config.json` in `outputs/checkpoints/main_grpo_300steps/final_adapter/`, no extra tokenizer files are needed for inference (no custom tokens were added to `Qwen/Qwen2.5-1.5B`). The following inference example is adapted from [`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb) (Cell 6), using `trust_remote_code=False` (as in `configs/base.yaml`) and non-deprecated `dtype=torch.float16`:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from src.prompts.r1_zero import build_r1_zero_prompt

base_model_id = "Qwen/Qwen2.5-1.5B"
adapter_dir = "outputs/checkpoints/main_grpo_300steps/final_adapter"

tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=quant_config,
    device_map="auto",
    dtype=torch.float16,
    trust_remote_code=False,
)
model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
model.eval()

prompt = build_r1_zero_prompt("Natalia sold clips to 48 of her friends in April...", prefill_think=False)
```

---

## 10. Known Issues & Limitations

### Artifact & Execution Caveats

1. **Erroneous `format_valid` flag in post-training validation JSONL:** In [`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb) (Cell 9), `evaluate_completion` passed `think_tag="<think>", answer_tag="<answer>"` (with angle brackets) instead of `"think"` and `"answer"` to `check_format_compliance`, causing all `1,600` completions in [`outputs/evaluations/post_training/gsm8k_validation_generations.jsonl`](outputs/evaluations/post_training/gsm8k_validation_generations.jsonl) to record `"format_valid": false`. Cell 11 audited and recomputed the true rate (**`99.0625%`**, `1,585 / 1,600`) and updated `gsm8k_validation_summary.json`, without rewriting the JSONL file. Any script reading the raw validation JSONL must recompute `format_valid` from `"text"`.
2. **Official test decoding mismatch (`base.yaml` vs. actual execution):** [`configs/base.yaml`](configs/base.yaml) specifies greedy decoding (`do_sample: false`, `temperature: 0.0`) for `gsm8k_test`, whereas [`notebooks/P3_7_Post_Training_Evaluation.ipynb`](notebooks/P3_7_Post_Training_Evaluation.ipynb) (Cell 12) and [`outputs/evaluations/post_training/gsm8k_test_summary.json`](outputs/evaluations/post_training/gsm8k_test_summary.json) actually evaluated `Pass@1` using stochastic sampling (`do_sample=True`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `samples_per_question=1`, seed `42 + source_index`).
3. **Hardcoded Google Colab paths:** Notebooks mount Google Drive and hardcode `PROJECT_ROOT = Path("/content/drive/MyDrive/AI_Research/deepseek-r1-reproduction")`; update this path before running locally or in another cloud environment.
4. **Missing `scripts/prepare_data.py`:** [`notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb`](notebooks/P2_5_GSM8K_Dataset_Preparation.ipynb) invokes `!python scripts/prepare_data.py ...` (and references `requirements.txt` and `tests/`), which are not present in this repository. Equivalent dataset-preparation logic is preserved in [`src/data/gsm8k.py`](src/data/gsm8k.py) alongside the already-generated `data/processed/*.jsonl` files.
5. **Missing training completion Parquet files:** Cells 22–23 of [`notebooks/P3_6_Main_GRPO_Training.ipynb`](notebooks/P3_6_Main_GRPO_Training.ipynb) read `60` step-level Parquet files (`outputs/checkpoints/main_grpo_300steps/completions/completions_*.parquet`) that are not stored in this repository, so Cells 22–23 cannot be re-executed verbatim without them. However, the exported row-level and aggregated outputs remain preserved under `outputs/figures/main_grpo_training/completion_analysis/`, including [`all_completion_analysis.csv`](outputs/figures/main_grpo_training/completion_analysis/all_completion_analysis.csv) (all `480` analyzed completions at the per-completion level), step-level CSV/JSON summaries, and figures.
6. **Planned ablations not executed:** All presets in [`configs/ablations.yaml`](configs/ablations.yaml) (reward ablations, hyperparameter sensitivity runs, `Qwen/Qwen2.5-1.5B-Instruct` control evaluation) and `math_500` out-of-domain evaluation are planned configurations only and were not run.

### Methodological Limitations

As documented in [EXPERIMENT_LIMITATIONS.md](EXPERIMENT_LIMITATIONS.md):

- **No baseline official test run:** Test-set results (`55.12%` strict `Pass@1`) reflect post-training performance only.
- **Limited scope and budget:** Only GSM8K was evaluated, using a 1.5B 4-bit QLoRA model trained for `300` steps (~`0.04` epochs), which does not establish convergence or broader reasoning generalization.
- **Format compliance vs. reasoning depth:** `98.33%–99.06%` format compliance demonstrates structured tagging rather than verified deeper reasoning. Rising `zero_std_group_fraction` (`0.60` at step 5 to `0.80` at step 300) indicates potential reward saturation.
- **No external or causal validation:** No human evaluation, no OOD benchmarks, no reward ablation experiments, no distillation, and no verified evidence of an emergent "aha moment" are claimed.

---

## 11. Research Scope

This repository documents a **small-scale GRPO reproduction inspired by DeepSeek-R1** designed to study RL fine-tuning feasibility on a single Tesla T4 GPU. It **does not claim to reproduce the full DeepSeek-R1 system**, its model scale, multi-stage training pipeline, or emergent reasoning dynamics.

## Trained Model Adapter

The trained LoRA adapter (300-step GRPO checkpoint) is hosted on Hugging Face:

**[TN1-GRPO GSM8K Qwen2.5-1.5B](https://huggingface.co/nhatquan32/tn1-grpo-gsm8k-qwen2.5-1.5b)**

- Base model: `Qwen/Qwen2.5-1.5B`
- Training method: QLoRA + GRPO
- Training steps: 300
- Adapter format: PEFT LoRA (`.safetensors`)

The adapter is not a standalone model. The base model must also be loaded to perform inference.

The uploaded adapter weights were verified against the original checkpoint using SHA256.
