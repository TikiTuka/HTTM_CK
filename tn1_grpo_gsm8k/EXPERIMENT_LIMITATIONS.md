# Experimental Scope, Differences and Limitations

## 1. Research Objective

This project implements a small-scale reproduction inspired by
"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via
Reinforcement Learning".

The main objective is to investigate whether Group Relative Policy
Optimization (GRPO), combined with rule-based accuracy and format
rewards, can improve mathematical reasoning behavior and structured
reasoning output in a small language model.

This project is an experimental reproduction at reduced scale.
It does not claim to reproduce the complete DeepSeek-R1 system.

## 2. Experimental Setup

| Component | Implementation |
|---|---|
| Base model | Qwen2.5-1.5B |
| Control model | Qwen2.5-1.5B-Instruct (planned control) |
| Training method | GRPO |
| SFT warm-up | None |
| Dataset | GSM8K |
| Training samples | 7,273 |
| Validation samples | 200 |
| Official test samples | 1,319 |
| Training steps | 300 |
| Quantization | 4-bit NF4 |
| Fine-tuning | LoRA / QLoRA |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Generation group size | 8 |
| Learning rate | 2e-5 |
| KL coefficient | 0.001 |
| Maximum completion length | 512 tokens |
| Hardware | NVIDIA Tesla T4 |

## 3. Reward Design

The training reward consists of two components:

R = 1.0 * R_accuracy + 0.2 * R_format

### Accuracy reward

The accuracy reward is assigned only when the final answer
inside the `<answer>...</answer>` tag matches the ground truth.

Malformed or missing answer tags receive zero accuracy reward.

### Format reward

The format reward encourages the completion to follow:

<think>reasoning</think>
<answer>final answer</answer>

The reasoning and answer bodies must be non-empty and satisfy
the strict output format.

## 4. Differences from the Original DeepSeek-R1 Paper

This implementation differs from the original work in several ways:

1. Model scale:
   The experiment uses Qwen2.5-1.5B rather than the large-scale
   models used in the DeepSeek-R1 research.

2. Training compute:
   Training is limited to 300 GRPO steps on a single NVIDIA Tesla T4.
   This is substantially smaller than the original training scale.

3. Fine-tuning method:
   QLoRA with 4-bit NF4 quantization and LoRA adapters is used
   to fit the experiment within limited GPU memory.

4. Dataset scope:
   GSM8K is used as the primary mathematical reasoning dataset.
   The broader multi-domain training and evaluation setup of the
   original research is not reproduced.

5. Reward design:
   The experiment uses a simplified rule-based combination of
   answer accuracy and output format rewards.

6. Training duration:
   The experiment does not establish that 300 steps are sufficient
   for reasoning capability to converge.

7. Evaluation:
   The main evaluation uses 200 validation questions with 8
   completions per question and 1,319 official test questions
   with one completion per question.

8. Ablations:
   The planned reward ablations and additional out-of-domain
   evaluations were not completed.

9. Distillation:
   No large reasoning model was used to generate a distillation
   dataset for training a smaller student model.

## 5. Experimental Results

### Validation

| Metric | Baseline | Post-training |
|---|---:|---:|
| Strict completion accuracy | 5.06% | 67.06% |
| Lenient completion accuracy | 20.31% | 67.19% |
| Format compliance | 11.75% | 99.06% |
| Think block rate | 26.00% | 99.31% |
| Mean completion tokens | 293.65 | 154.56 |
| Max-length rate | 20.87% | 0.63% |

The validation evaluation contains 200 questions and 8
completions per question.

### Official GSM8K Test

| Metric | Result |
|---|---:|
| Questions | 1,319 |
| Strict Pass@1 | 55.12% |
| Lenient Pass@1 | 55.27% |
| Format compliance | 98.33% |
| Think block rate | 98.86% |
| Mean completion tokens | 155.41 |
| Max-length rate | 0.61% |

The official test set was not used for training or reward tuning.

## 6. Interpretation and Limitations

1. Validation improvement does not by itself establish general
   reasoning capability beyond GSM8K.

2. The official test result is a post-training result only.
   A corresponding baseline official-test evaluation was not
   conducted, so a direct test-set improvement cannot be claimed.

3. Validation uses Pass@8 while the official test uses Pass@1.
   These metrics should not be compared as if they were equivalent.

4. High format compliance demonstrates structured output behavior,
   not necessarily deeper reasoning ability.

5. The increase in zero-standard-deviation reward groups toward
   the end of training suggests possible reward saturation.
   This should be considered when interpreting optimization behavior.

6. No independent human evaluation or external reasoning benchmark
   was conducted.

7. No causal conclusion about the separate contribution of each
   reward component can be made because the planned ablations
   were not completed.

8. No verified evidence is available to claim the emergence of
   an "aha moment" or the same reasoning dynamics described
   in the original DeepSeek-R1 research.

## 7. Reproducibility and Artifact Preservation

The project preserves:

- Training notebooks and configurations.
- Processed GSM8K datasets.
- Final LoRA adapter weights.
- Training state and reward diagnostics.
- Baseline, validation and official-test generations.
- Evaluation summaries and figures.
- A backup manifest with SHA256 hashes.

The generation files were checked for record counts, unique
sample identifiers and byte-level equality between the original
files and their backup copies.

## 8. Conclusion

The experiment demonstrates that a small Qwen2.5-1.5B model
can be fine-tuned using GRPO with a combined accuracy and
format reward under limited GPU resources.

The model achieved 55.12% strict Pass@1 on the GSM8K official
test set and 98.33% format compliance.

These findings support the feasibility of small-scale GRPO
experimentation. However, the results should be interpreted
within the scope of the selected model, dataset, training budget
and simplified reward design.

This work should therefore be described as a small-scale
GRPO reproduction inspired by DeepSeek-R1, rather than a
complete reproduction of the original DeepSeek-R1 system.
