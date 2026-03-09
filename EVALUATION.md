# DPO Checkpoint Evaluation: Methodology and Results

## Overview

We evaluated 43 DPO (Direct Preference Optimization) training checkpoints across 4 hyperparameter configurations, 3 random seeds, and multiple training steps. All checkpoints were fine-tuned from the **marin-8b-instruct** base model. Evaluation was performed on three benchmarks: Paloma (language modeling), C4-en (language modeling), and MMLU dev (multiple-choice question answering).

## Hyperparameter Configurations

| Config | DPO β | Learning Rate | Seeds | Steps Evaluated |
|--------|-------|--------------|-------|-----------------|
| `beta0.01_lr5e-7` | 0.01 | 5×10⁻⁷ | 0, 1, 2 | 600, 800, 849 |
| `beta0.01_lr7.5e-7` | 0.01 | 7.5×10⁻⁷ | 0, 1, 2 | 200, 400, 600, 800, 849 |
| `beta0.1_lr5e-7` | 0.1 | 5×10⁻⁷ | 0, 1, 2 | 600, 800, 849 |
| `beta0.1_lr7.5e-7` | 0.1 | 7.5×10⁻⁷ | 0, 1, 2 | 200, 400, 600, 800, 849 |

Total: 43 checkpoints. Not all seeds have checkpoints at all steps (see Appendix A for full coverage).

## Evaluation Datasets

We used fixed, cached subsets of three evaluation benchmarks to ensure reproducibility across runs. Subsets were sampled once and saved to disk; all evaluation runs read from the local cache with no network access to HuggingFace during evaluation.

### Paloma (C4-en subset)

- **Source**: `allenai/paloma`, config `c4_en`, split `val`
- **Sampling**: 1,000 documents uniformly sampled (without replacement) from 2,091 total, using `datasets.Dataset.shuffle(seed=42)` followed by `.select(range(1000))`
- **Metric**: Average cross-entropy loss (nats) and perplexity over all tokens
- **Purpose**: Measures general language modeling quality on web text drawn from the Paloma evaluation suite

### C4-en (Validation)

- **Source**: `allenai/c4`, config `en`, split `validation`
- **Sampling**: 1,000 documents uniformly sampled from 364,608 total, using `random.Random(seed=42).sample()` after streaming all validation rows
- **Metric**: Average cross-entropy loss (nats) and perplexity over all tokens
- **Purpose**: Measures language modeling quality on held-out C4 web text, the same domain as pretraining data

### MMLU (Dev)

- **Source**: `cais/mmlu`, config `all`, split `dev`
- **Sampling**: Full split used (285 questions, no subsampling needed)
- **Metric**: Accuracy (fraction of questions where the model assigns highest probability to the correct answer letter A/B/C/D) and average NLL of the correct answer
- **Purpose**: Measures factual knowledge and reasoning across 57 academic subjects

### Sampling Methodology

For Paloma and C4-en, we used a **load-fully, shuffle, select** approach rather than streaming with a shuffle buffer. This guarantees a true uniform random sample (no buffer-size bias) and is fully deterministic given the seed. The C4-en validation split (364,608 rows) was streamed to avoid downloading the full C4 training set (~300 GB), collected in memory, then sampled with Python's `random.Random(seed=42)`. All cached datasets include a `metadata.json` recording the source, config, split, seed, sample count, and total row count.

## Evaluation Methodology

### Language Modeling (Paloma, C4-en)

For each document in the evaluation subset:
1. Tokenize with the model's tokenizer, truncating to a maximum sequence length of 4,096 tokens and padding within batches (batch size = 4)
2. Compute causal language modeling loss: the model predicts each token from all preceding tokens, with padding positions masked (label = -100)
3. Accumulate the total cross-entropy loss and total number of valid (non-padding, non-first) tokens across all documents

The reported **average loss** is the total cross-entropy (in nats) divided by the total number of predicted tokens. **Perplexity** is exp(average loss). This is a document-level token-weighted average — longer documents contribute more to the final metric, which reflects the model's performance on a representative sample of text.

### Multiple-Choice QA (MMLU)

For each MMLU question:
1. Format the prompt as:
   ```
   Question: {question}
   A. {choice_A}
   B. {choice_B}
   C. {choice_C}
   D. {choice_D}
   Answer:
   ```
2. Run a forward pass and extract log-probabilities at the last token position
3. Compare the log-probabilities of the four answer letter tokens (A, B, C, D)
4. The model's prediction is the letter with the highest log-probability (lowest NLL)

**Accuracy** is the fraction of questions answered correctly. We also report the average NLL of the correct answer token as a calibration measure.

### Compute

All evaluations were run on a single NVIDIA B200 GPU using bfloat16 precision. Each checkpoint evaluation takes approximately 1 minute (25s Paloma + 25s C4 + 4s MMLU). The baseline model and all 43 DPO checkpoints were evaluated with identical code, data, and hyperparameters.

## Results

### Baseline (marin-8b-instruct, Step 0)

| Benchmark | Loss | Perplexity | Accuracy | Tokens/Questions |
|-----------|------|------------|----------|------------------|
| Paloma | 2.6406 | 14.02 | — | 431,137 tokens |
| C4-en | 2.6891 | 14.72 | — | 436,723 tokens |
| MMLU | — | — | 58.25% (166/285) | 285 questions |

### Final Step (849) — Mean ± Std Across 3 Seeds

| Config | Paloma Loss | Paloma PPL | C4 Loss | C4 PPL | MMLU Acc |
|--------|------------|------------|---------|--------|----------|
| **Baseline** | **2.6406** | **14.02** | **2.6891** | **14.72** | **58.25%** |
| `β=0.01, lr=5e-7` | 2.6737 ± 0.0003 | 14.49 | 2.7232 ± 0.0002 | 15.23 | 59.65% ± 0.29% |
| `β=0.01, lr=7.5e-7` | 2.6807 ± 0.0002 | 14.59 | 2.7301 ± 0.0001 | 15.33 | 60.35% ± 0.29% |
| `β=0.1, lr=5e-7` | 2.6515 ± 0.0002 | 14.17 | 2.7005 ± 0.0001 | 14.89 | 58.48% ± 0.72% |
| `β=0.1, lr=7.5e-7` | 2.6597 ± 0.0001 | 14.29 | 2.7086 ± 0.0001 | 15.01 | 59.42% ± 0.17% |

### Key Findings

1. **All DPO configurations increase language modeling loss relative to the baseline.** This is expected: DPO fine-tuning optimizes for preference alignment, which can degrade raw next-token prediction. The increase ranges from +0.011 nats (β=0.1, lr=5e-7) to +0.040 nats (β=0.01, lr=7.5e-7) on Paloma.

2. **Higher β (0.1) preserves language modeling quality better than lower β (0.01).** The β=0.1 configurations have Paloma losses closer to the baseline (14.17–14.29 PPL vs. 14.02 baseline), while β=0.01 configurations diverge more (14.49–14.59 PPL). This is consistent with β controlling the strength of the KL penalty against the reference model — higher β constrains the policy closer to the base model.

3. **Lower β (0.01) achieves higher MMLU accuracy.** Despite worse language modeling metrics, β=0.01 configurations show the best MMLU gains: up to 60.35% (β=0.01, lr=7.5e-7) vs. 58.25% baseline, a +2.1 percentage point improvement. This suggests the preference optimization signal is stronger with lower β, at the cost of more deviation from the base model's distribution.

4. **Higher learning rate (7.5e-7) amplifies the effect of DPO in both directions.** Compared to lr=5e-7, the higher learning rate leads to both more language modeling degradation and more MMLU improvement, indicating faster and stronger adaptation to the preference signal.

5. **Training dynamics plateau by step 600.** For configurations with checkpoints at steps 200–849, the metrics largely stabilize after step 600. For example, β=0.01, lr=7.5e-7 shows Paloma loss moving from 2.6365 (step 200) → 2.6804 (step 600) → 2.6807 (step 849). The bulk of the change happens in the first 400 steps.

6. **Very low variance across seeds.** Standard deviations across 3 random seeds are consistently below 0.001 for loss metrics and below 1% for MMLU accuracy, indicating stable training dynamics for all configurations.

7. **Perplexity increase at step 200 is lowest.** The earliest checkpoints (step 200, available for lr=7.5e-7 configs) show Paloma PPL of ~13.96–14.03, which is actually *lower* than the baseline's 14.02 for β=0.01. This transient improvement may reflect early regularization effects before the preference signal dominates.

### Trade-off Summary

There is a clear **alignment tax** on language modeling: all DPO runs increase perplexity. The magnitude of this tax is controlled by β:

- **β=0.1**: Small alignment tax (+0.15–0.27 PPL), modest MMLU gains (+0.2–1.2%)
- **β=0.01**: Larger alignment tax (+0.47–0.57 PPL), stronger MMLU gains (+1.4–2.1%)

The best configuration depends on the application's priorities. If preserving language modeling quality is paramount, β=0.1 with lr=5e-7 offers the smallest perplexity increase. If maximizing downstream task performance (MMLU) is the goal, β=0.01 with lr=7.5e-7 yields the highest accuracy.

## Reproducibility

### Code

| Script | Purpose |
|--------|---------|
| `download_eval_data.py` | One-time download and caching of evaluation subsets |
| `evaluate.py` | Evaluate a single checkpoint on all three benchmarks |
| `evaluate_baseline.py` | Evaluate the marin-8b-instruct baseline model |
| `run_all.sh` | Run `evaluate.py` sequentially over all checkpoints |
| `plot_results.py` | Generate loss/perplexity/accuracy plots over training steps |
| `aggregate_results.py` | Aggregate results into summary tables |

### Data Caching

All evaluation data is cached in `data/` with metadata:

```
data/
├── paloma_c4en_val_1000/    # 1,000 docs from allenai/paloma c4_en val (seed=42)
│   └── metadata.json
├── c4_en_val_1000/          # 1,000 docs from allenai/c4 en validation (seed=42)
│   └── metadata.json
└── mmlu_dev/                # 285 questions from cais/mmlu all dev (full split)
    └── metadata.json
```

To reproduce from scratch:
```bash
source .venv/bin/activate
python download_eval_data.py --output_dir data/ --seed 42
python evaluate_baseline.py --device cuda:0
bash run_all.sh 0   # runs all 43 checkpoints sequentially on GPU 0
python plot_results.py
```

### Environment

- **Model**: marin-8b-instruct (8B parameter causal LM)
- **Hardware**: NVIDIA B200 (183 GB VRAM)
- **Precision**: bfloat16
- **Max sequence length**: 4,096 tokens
- **Batch size**: 4
- **Framework**: PyTorch + HuggingFace Transformers
- **Dataset library**: HuggingFace Datasets

## Appendix A: Full Checkpoint Coverage

| Config | Seed | Available Steps |
|--------|------|----------------|
| `beta0.01_lr5e-7` | seed0 | 600, 800, 849 |
| `beta0.01_lr5e-7` | seed1 | 600, 800, 849 |
| `beta0.01_lr5e-7` | seed2 | 849 |
| `beta0.01_lr7.5e-7` | seed0 | 200, 400, 600, 800, 849 |
| `beta0.01_lr7.5e-7` | seed1 | 200, 400, 600, 800, 849 |
| `beta0.01_lr7.5e-7` | seed2 | 200, 400, 600, 800, 849 |
| `beta0.1_lr5e-7` | seed0 | 600, 800, 849 |
| `beta0.1_lr5e-7` | seed1 | 600, 800, 849 |
| `beta0.1_lr5e-7` | seed2 | 800, 849 |
| `beta0.1_lr7.5e-7` | seed0 | 200, 400, 600, 800, 849 |
| `beta0.1_lr7.5e-7` | seed1 | 600, 800, 849 |
| `beta0.1_lr7.5e-7` | seed2 | 200, 400, 600, 800, 849 |

## Appendix B: Plots

All plots are saved in `plots/` and show metrics over training steps, with one line per HP configuration (mean across seeds) and shaded ±1 standard deviation bands. The step-0 data point is the marin-8b-instruct baseline.

- `plots/paloma_loss.png` — Paloma cross-entropy loss over training
- `plots/paloma_ppl.png` — Paloma perplexity over training
- `plots/c4_loss.png` — C4-en cross-entropy loss over training
- `plots/c4_ppl.png` — C4-en perplexity over training
- `plots/mmlu_acc.png` — MMLU dev accuracy over training
