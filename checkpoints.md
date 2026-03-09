# DPO Sweep Checkpoints

All runs trained for 850 steps on Marin 8B Instruct with Bloom SpecEval v2 preference data.
HF-compatible checkpoints saved every 200 steps + final step 849.

## lr=5e-7 (GCS bucket: `marin-us-east5`)

### β=0.01, lr=5e-7

| Run | Seed | Step | GCS Path |
|---|---|---|---|
| `bloom_speceval_v2_marin_instruct_beta0.01_seed0-e2b733` | 0 | 600 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed0-e2b733/hf/step-600` |
| | | 800 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed0-e2b733/hf/step-800` |
| | | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed0-e2b733/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.01_seed1-b58d29` | 1 | 600 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed1-b58d29/hf/step-600` |
| | | 800 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed1-b58d29/hf/step-800` |
| | | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed1-b58d29/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.01_seed2-e5e379` | 2 | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_seed2-e5e379/hf/step-849` |

### β=0.1, lr=5e-7

| Run | Seed | Step | GCS Path |
|---|---|---|---|
| `bloom_speceval_v2_marin_instruct_beta0.1_seed0-4f9703` | 0 | 600 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed0-4f9703/hf/step-600` |
| | | 800 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed0-4f9703/hf/step-800` |
| | | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed0-4f9703/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.1_seed1-fc9bf8` | 1 | 600 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed1-fc9bf8/hf/step-600` |
| | | 800 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed1-fc9bf8/hf/step-800` |
| | | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed1-fc9bf8/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.1_seed2-c75abf` | 2 | 800 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed2-c75abf/hf/step-800` |
| | | 849 | `gs://marin-us-east5/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_seed2-c75abf/hf/step-849` |

## lr=7.5e-7 (GCS bucket: `marin-us-central1`)

### β=0.01, lr=7.5e-7

| Run | Seed | Step | GCS Path |
|---|---|---|---|
| `bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e` | 0 | 200 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e/hf/step-200` |
| | | 400 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e/hf/step-400` |
| | | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed0-872f2e/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e` | 1 | 200 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e/hf/step-200` |
| | | 400 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e/hf/step-400` |
| | | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed1-fa177e/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43` | 2 | 200 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43/hf/step-200` |
| | | 400 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43/hf/step-400` |
| | | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.01_lr7.5e-7_seed2-f04b43/hf/step-849` |

### β=0.1, lr=7.5e-7

| Run | Seed | Step | GCS Path |
|---|---|---|---|
| `bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad` | 0 | 200 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad/hf/step-200` |
| | | 400 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad/hf/step-400` |
| | | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed0-cc50ad/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed1-5f2398` | 1 | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed1-5f2398/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed1-5f2398/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed1-5f2398/hf/step-849` |
| `bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace` | 2 | 200 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace/hf/step-200` |
| | | 400 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace/hf/step-400` |
| | | 600 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace/hf/step-600` |
| | | 800 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace/hf/step-800` |
| | | 849 | `gs://marin-us-central1/checkpoints/dpo/bloom_speceval_v2_marin_instruct_beta0.1_lr7.5e-7_seed2-f57ace/hf/step-849` |

## Summary

| Config | Seeds | Final Checkpoints (step-849) | Bucket |
|---|---|---|---|
| β=0.01, lr=5e-7 | 0, 1, 2 | 3 | `marin-us-east5` |
| β=0.01, lr=7.5e-7 | 0, 1, 2 | 3 | `marin-us-central1` |
| β=0.1, lr=5e-7 | 0, 1, 2 | 3 | `marin-us-east5` |
| β=0.1, lr=7.5e-7 | 0, 1, 2 | 3 | `marin-us-central1` |
| **Total** | | **12** | |

## W&B Project

All runs are tracked in [`marin-community/dpo`](https://wandb.ai/marin-community/dpo) on Weights & Biases.

## Base Model

All DPO runs start from [`marin-community/marin-8b-instruct`](https://huggingface.co/marin-community/marin-8b-instruct) (Llama 3, 8B params, SFT baseline).
