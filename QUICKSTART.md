# AECRL Quick Start Guide

This guide will help you get started with AECRL training in 5 minutes.

## Installation

```bash
# 1. Create conda environment
conda create -n aecrl python=3.11 -y
conda activate aecrl

# 2. Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install package
pip install -e .
```

## Quick Test Run (No GPU Required)

For a quick test without a GPU or to verify installation:

```bash
# Run with minimal dataset (100 samples, skip entropy init)
python scripts/train.py \
    --config configs/base_config.yaml \
    --max_train_samples 100 \
    --skip_entropy_init \
    --no_wandb
```

This will:
- Load a small subset of the dataset (100 samples)
- Skip initial entropy computation (uses random initialization)
- Train for a few steps to verify everything works
- Save checkpoints to `./checkpoints/`

## Full Training (GPU Required)

### Option 1: Train on GSM8K with Qwen 0.5B

```bash
python scripts/train.py --config configs/qwen_0.5b.yaml
```

Requirements:
- GPU with 8GB+ VRAM (RTX 3070 or better)
- ~10 hours training time
- Expected performance: ~62% on GSM8K

### Option 2: Train on Mixed Dataset (GSM8K + MATH)

```bash
python scripts/train.py \
    --config configs/qwen_0.5b.yaml \
    --dataset mixed
```

### Option 3: Train Larger Model (Qwen 1.5B)

```bash
python scripts/train.py --config configs/qwen_1.7b.yaml
```

Requirements:
- GPU with 16GB+ VRAM (RTX 3090 or better)

## Understanding the Training Process

AECRL training happens in 2 phases:

### Phase 1: Initial Entropy Estimation (~1-2 hours)

```
Computing initial semantic entropy...
  Processed 100/7473 tasks
  Processed 200/7473 tasks
  ...

Curriculum Bucket Distribution:
  Easy:   2451 tasks (avg entropy: 0.24)
  Medium: 2982 tasks (avg entropy: 0.52)
  Hard:   2040 tasks (avg entropy: 0.89)
```

This computes semantic entropy for each task to determine initial difficulty.

### Phase 2: GRPO Training with Curriculum (~8-10 hours)

```
Epoch 1/3
============================================================
Step 0/1868: {'avg_reward': 0.45, 'curriculum_weights': {...}}
...
Updating entropy scores at step 500...
  Bucket sizes: E=2683, M=2856, H=1934
```

The model trains while the curriculum automatically adapts based on improving performance.

## Monitoring Training

### With Weights & Biases (Recommended)

```bash
# Login to wandb
wandb login

# Train with wandb logging
python scripts/train.py --config configs/qwen_0.5b.yaml
```

View metrics at: https://wandb.ai/your-username/aecrl

Key metrics to watch:
- **Average Reward**: Should increase over time
- **Token Entropy**: Should remain stable (not collapse)
- **Bucket Distribution**: Tasks should flow from Hard→Easy
- **Curriculum Weights**: Easy decreases, Hard increases

### Without Weights & Biases

```bash
# Train without wandb
python scripts/train.py --config configs/qwen_0.5b.yaml --no_wandb
```

Metrics will be printed to console only.

## Checkpoints

Checkpoints are saved to `./checkpoints/` by default:

```
checkpoints/
├── checkpoint-epoch-1/
│   ├── adapter_model.bin        # LoRA weights
│   ├── adapter_config.json
│   ├── trainer_state.pt         # Optimizer, scheduler, training stats
│   └── curriculum_state.json    # Curriculum state
├── checkpoint-epoch-2/
└── final_model/
```

To resume training from a checkpoint (NEW!):
```bash
python scripts/train.py \
    --config configs/qwen_0.5b.yaml \
    --resume_from checkpoints/checkpoint-epoch-1
```

The resume functionality will:
- Load model weights (LoRA adapter or full model)
- Restore optimizer and LR scheduler state
- Continue from the saved epoch and step
- Restore curriculum entropy scores

## Evaluation (Coming Soon)

```bash
# Evaluate on GSM8K test set
python scripts/evaluate.py \
    --model_path checkpoints/final_model \
    --datasets gsm8k math500
```

## Common Issues

### Out of Memory (OOM)

**Solution 1**: Reduce batch size
```yaml
# In configs/your_config.yaml
training:
  batch_size: 2  # Reduce from 4
  gradient_accumulation_steps: 8  # Increase from 4
```

**Solution 2**: Use smaller model
```bash
python scripts/train.py --config configs/qwen_0.5b.yaml  # Instead of 1.7b
```

### Slow Entropy Computation

**Solution**: Reduce number of samples
```yaml
# In configs/your_config.yaml
entropy:
  num_samples: 4  # Reduce from 8 (faster but less accurate)
```

Or skip for testing:
```bash
python scripts/train.py --skip_entropy_init
```

### Missing Dependencies

```bash
# Install missing packages
pip install transformers datasets peft accelerate

# Or reinstall all
pip install -r requirements.txt --upgrade
```

## Next Steps

1. **Customize Configuration**: Edit `configs/base_config.yaml` to adjust hyperparameters
2. **Custom Datasets**: Add your own datasets in `src/data/datasets.py`
3. **Custom Rewards**: Define custom reward functions in `src/rewards/reward_functions.py`
4. **Analysis**: Use notebooks in `notebooks/` to analyze training results

## Getting Help

- **Documentation**: See [README.md](README.md) for full documentation
- **Issues**: Report bugs on GitHub Issues
- **Technical Spec**: See [AECRL_Technical_Specification.docx](AECRL_Technical_Specification.docx)

## Summary of Commands

```bash
# Quick test (no GPU)
python scripts/train.py --max_train_samples 100 --skip_entropy_init --no_wandb

# Full training (Qwen 0.5B on GSM8K)
python scripts/train.py --config configs/qwen_0.5b.yaml

# Full training (Mixed dataset)
python scripts/train.py --config configs/qwen_0.5b.yaml --dataset mixed

# Run tests
pytest tests/ -v

# Format code
black src/ tests/ scripts/
```

Happy training! 🚀
