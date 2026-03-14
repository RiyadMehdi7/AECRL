# AECRL: Adaptive Entropy-Guided Curriculum Reinforcement Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A novel training framework for small reasoning models (0.5B-3B parameters) that combines semantic entropy-based difficulty estimation with adaptive curriculum learning for reinforcement learning from human feedback (RLHF).

## ✅ Implementation Status

**All Phases Complete**: 1-5 ✅ (Training | Evaluation | Baselines | Analysis | Logging)

**Fully implemented features:**
- ✅ AECRL training with adaptive curriculum learning
- ✅ Three baseline methods (Vanilla GRPO, Static Curriculum, Two-Stage)
- ✅ Model evaluation with pass@k and maj@k metrics
- ✅ Curriculum visualization and analysis tools
- ✅ Resume from checkpoints with full state recovery
- ✅ Comprehensive WandB logging with sample predictions
- ✅ Automatic checkpoint cleanup

**Quick start**: See [QUICKSTART.md](QUICKSTART.md) | **Colab**: See [COLAB_GUIDE.md](COLAB_GUIDE.md)

## 🎯 Core Innovation

Unlike existing approaches that use static difficulty labels or external metrics, **AECRL uses the model's own semantic entropy on each task as a dynamic difficulty measure**. Tasks where the model produces high semantic entropy (diverse, inconsistent answers) are considered "hard" for that model at that point in training.

This creates a self-referential curriculum where:
- High entropy tasks → model uncertain → classified as "hard" → sampled less initially
- As model improves → entropy decreases → task promoted to "easier" category
- Curriculum naturally adapts to model's learning progress

## 📊 Key Features

1. **Semantic Entropy Estimator**: Computes per-task difficulty based on model uncertainty
2. **Adaptive Curriculum Scheduler**: Dynamically adjusts task sampling based on entropy thresholds
3. **GRPO Trainer**: Group Relative Policy Optimization for stable RL training
4. **Entropy Regularization**: Token-level entropy preservation to prevent collapse
5. **Comprehensive Evaluation**: pass@k, maj@k, and entropy reduction metrics

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AECRL TRAINING LOOP                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Dataset ───▶ Entropy Estimator ───▶ Curriculum Pool       │
│  (GSM8K/MATH)    (per-task SE)         (Easy/Med/Hard)     │
│                                               │             │
│                    Entropy Thresholds         │             │
│                    (Updated per epoch) ◀──────┘             │
│                           │                                 │
│                           ▼                                 │
│                  Adaptive Scheduler                         │
│                  (Sample by Bucket)                         │
│                           │                                 │
│                           ▼                                 │
│                    GRPO Trainer ───▶ Reward Functions       │
│                 (AECRL loop)        (Correctness + Format   │
│                           │          + Entropy)             │
│                           ▼                                 │
│                   Updated Policy ───▶ Re-estimate Entropy   │
│                   (LLM Weights)          (loop)             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
aecrl/
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   ├── base_config.yaml          # Base configuration
│   ├── qwen_0.5b.yaml            # Qwen 0.5B specific
│   ├── qwen_1.7b.yaml            # Qwen 1.7B specific
│   └── llama_1b.yaml             # Llama 1B specific
├── src/
│   ├── entropy/
│   │   └── semantic_entropy.py   # Semantic entropy computation
│   ├── curriculum/
│   │   ├── config.py             # Curriculum config
│   │   └── scheduler.py          # Adaptive scheduler
│   ├── rewards/
│   │   └── reward_functions.py   # Reward functions
│   ├── training/
│   │   ├── grpo_wrapper.py       # GRPO trainer wrapper
│   │   └── entropy_regularization.py
│   ├── data/
│   │   ├── datasets.py           # Dataset loaders
│   │   └── preprocessing.py      # Prompt formatting
│   └── evaluation/
│       └── metrics.py            # Evaluation metrics
├── scripts/
│   └── train.py                  # Main training script
├── notebooks/
│   └── exploration.ipynb         # Analysis notebooks
└── tests/
    ├── test_entropy.py
    ├── test_scheduler.py
    └── test_rewards.py
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/aecrl.git
cd aecrl

# Create environment
conda create -n aecrl python=3.11 -y
conda activate aecrl

# Install PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install requirements
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Basic Training

```bash
# Train with default config (Qwen 0.5B on GSM8K)
python scripts/train.py --config configs/qwen_0.5b.yaml

# Force device selection (auto/cpu/cuda/tpu)
python scripts/train.py --config configs/qwen_0.5b.yaml --device auto

# Train on mixed dataset (GSM8K + MATH)
python scripts/train.py --config configs/qwen_0.5b.yaml --dataset mixed

# Train without wandb logging
python scripts/train.py --config configs/base_config.yaml --no_wandb

# Quick test run (small dataset)
python scripts/train.py \
    --config configs/base_config.yaml \
    --max_train_samples 100 \
    --skip_entropy_init
```

### Evaluation

```bash
# Evaluate trained model on test set
python scripts/test_model.py \
    --model_path ./checkpoints/final_model \
    --datasets gsm8k math500 \
    --num_samples 8 \
    --output results.json

# Evaluate with different number of samples
python scripts/test_model.py \
    --model_path ./checkpoints/aecrl/final_model \
    --datasets gsm8k \
    --num_samples 16 \
    --batch_size 8
```

### Curriculum Analysis & Visualization

```bash
# Generate all visualizations from training run
python scripts/analyze_curriculum.py \
    --history ./checkpoints/aecrl/curriculum_history.json \
    --output_dir ./figures \
    --format pdf

# Generate specific plots only
python scripts/analyze_curriculum.py \
    --history ./checkpoints/aecrl/curriculum_history.json \
    --plots buckets entropy transitions \
    --format png

# Customize entropy plot
python scripts/analyze_curriculum.py \
    --history curriculum_history.json \
    --plots entropy \
    --max_tasks 50  # Show more task trajectories
```

**Generated visualizations:**
- `bucket_distribution.{format}` - Stacked area plot of easy/medium/hard task distribution over time
- `entropy_evolution.{format}` - Per-task entropy trajectories showing model learning
- `transition_matrix.{format}` - Heatmap of task movements between buckets
- `learning_curves.{format}` - Training metrics (loss, reward, KL divergence, accuracy)
- `sampling_weights.{format}` - Evolution of curriculum sampling weights

### Baseline Comparisons

Run all three baseline methods for comparison:

```bash
# 1. AECRL (Adaptive curriculum with continuous re-estimation)
python scripts/train.py --config configs/base_config.yaml

# 2. Vanilla GRPO (No curriculum, uniform sampling)
python scripts/train.py --config configs/baselines/vanilla_grpo.yaml

# 3. Static Curriculum (E2H style - compute once, never update)
python scripts/train.py --config configs/baselines/static_curriculum.yaml

# 4. Two-Stage Curriculum (SENT style - easy first 50%, then all)
python scripts/train.py --config configs/baselines/twostage_curriculum.yaml

# Evaluate all methods
for method in aecrl vanilla_grpo static_curriculum twostage_curriculum; do
    python scripts/test_model.py \
        --model_path ./checkpoints/${method}/final_model \
        --datasets gsm8k math500 \
        --num_samples 8 \
        --output results_${method}.json
done
```

## ⚙️ Configuration

Key configuration parameters in `configs/base_config.yaml`:

```yaml
# Model Configuration
model:
  name: "Qwen/Qwen2.5-0.5B-Instruct"
  use_lora: true
  lora_r: 16

# Training Configuration
training:
  num_epochs: 3
  batch_size: 4
  learning_rate: 1.0e-5

# Entropy Configuration
entropy:
  num_samples: 8              # M samples for SE estimation
  sample_temperature: 0.7

# Curriculum Configuration
curriculum:
  low_threshold: 0.3          # Below = Easy
  high_threshold: 0.7         # Above = Hard
  update_frequency: 500       # Steps between re-estimation
  initial_easy_weight: 0.6
  final_hard_weight: 0.5

# GRPO Configuration
grpo:
  num_generations: 8          # G in paper
  temperature: 0.7
  beta: 0.04                  # KL penalty coefficient
```

## 📈 Expected Results

Performance on GSM8K (estimated for Qwen-0.5B):

| Method | GSM8K pass@1 | MATH-500 | Training Time |
|--------|--------------|----------|---------------|
| Base Model | ~35% | ~15% | - |
| Vanilla GRPO | ~55% | ~22% | ~8 hours |
| **AECRL (Ours)** | **~62%** | **~26%** | ~10 hours* |

*Includes entropy computation overhead. Numbers are estimates on RTX 4090.

## 🔬 Research Contribution

### Comparison with Existing Work

| Method | What They Do | What's Missing |
|--------|--------------|----------------|
| E2H Reasoner | Curriculum (easy→hard) | Uses static error rate, not adaptive |
| SENT | Entropy for curriculum + regularization | Pre-computed entropy, 2 fixed stages only |
| **AECRL (Ours)** | Dynamic entropy-based curriculum | **Continuous re-estimation, adaptive thresholds** |

### Key Innovations

1. **Self-Referential Curriculum**: Difficulty is measured by the model's own uncertainty
2. **Continuous Adaptation**: Entropy is re-estimated throughout training
3. **Dual Entropy Mechanisms**:
   - Semantic entropy for curriculum (what tasks to sample)
   - Token entropy regularization (preventing mode collapse)

## 📚 Datasets

Supported datasets:
- **GSM8K**: 7,473 grade school math problems
- **MATH**: 7,500 competition math problems (5 difficulty levels)
- **MATH-500**: Curated subset of 500 representative problems

## 💻 Hardware Requirements

| Model Size | Min VRAM | Recommended GPU |
|------------|----------|----------------|
| 0.5B | 8GB | RTX 3070/3080 |
| 1.5B-1.7B | 16GB | RTX 3090/4080 |
| 3B | 24GB | RTX 4090/A5000 |

## 🔧 Advanced Usage

### Custom Reward Functions

```python
from src.rewards.reward_functions import REWARD_FUNCTIONS

def custom_reward(prompts, completions, ground_truths, **kwargs):
    # Your custom reward logic
    return rewards

REWARD_FUNCTIONS['custom'] = custom_reward
```

### Custom Curriculum Thresholds

```python
from src.curriculum import CurriculumConfig

config = CurriculumConfig(
    low_threshold=0.2,   # More tasks in "easy" bucket
    high_threshold=0.8,  # Fewer tasks in "hard" bucket
    update_frequency=250  # More frequent updates
)
```

## 📊 Monitoring Training

The training script logs to Weights & Biases automatically. Key metrics to watch:

- **Average Reward**: Should increase over time
- **Token Entropy**: Should remain stable (not collapse to near-zero)
- **Bucket Distribution**: Tasks should flow from Hard→Medium→Easy
- **Curriculum Weights**: Easy weight decreases, Hard weight increases

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_entropy.py -v

# Run with coverage
pytest --cov=src tests/
```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{aecrl2026,
  title={AECRL: Adaptive Entropy-Guided Curriculum Reinforcement Learning for Small Reasoning Models},
  author={Riyad Mehdiyev},
  year={2026}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- GRPO-style RL loop implemented in `src/training/grpo_wrapper.py`
- Uses [HuggingFace Transformers](https://github.com/huggingface/transformers)
- Inspired by E2H Reasoner and SENT papers

## 📧 Contact

For questions or issues, please:
- Open a GitHub issue
- Email: your.email@example.com

---

**Note**: This is a research implementation. For production use, additional testing and optimization may be required.
