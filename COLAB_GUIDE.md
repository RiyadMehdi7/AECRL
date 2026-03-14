# Training AECRL on Google Colab

Yes, you can train AECRL on Google Colab! Here's what you need to know:

## 🎯 Quick Answer

| Model | Colab Tier | Training Time | Expected Accuracy |
|-------|-----------|---------------|-------------------|
| **Qwen 0.5B** | ✅ Free (T4) | ~6-8 hours | ~55-60% GSM8K |
| Qwen 1.5B | 🟡 Pro (V100) | ~10-12 hours | ~60-65% GSM8K |
| Qwen 3B | 🔴 Pro+ (A100) | ~15-18 hours | ~65-70% GSM8K |

**Recommendation**: Start with **Qwen 0.5B on Colab Free** - it works well and fits within time limits!

## 🚀 Quick Start (5 Steps)

### 1. Open Colab and Enable GPU
```
Runtime → Change runtime type → GPU (T4)
```

### 2. Clone Repository
```bash
!git clone https://github.com/yourusername/aecrl.git
%cd aecrl
```

Or upload files manually to Colab.

### 3. Install Dependencies
```bash
!pip install -q -r requirements.txt
!pip install -q -e .
```

### 4. Mount Google Drive (Important!)
```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/AECRL/checkpoints
```

### 5. Start Training
```bash
# Quick test (10 minutes)
!python scripts/train.py \
    --config configs/base_config.yaml \
    --max_train_samples 100 \
    --skip_entropy_init \
    --no_wandb

# Full training (6-8 hours)
!python scripts/train.py \
    --config configs/base_config.yaml \
    --output_dir /content/drive/MyDrive/AECRL/checkpoints
```

## ⚠️ Important Considerations

### Memory Constraints

**Colab Free (15GB RAM, 15GB VRAM)**
- ✅ Qwen 0.5B - Works well
- ❌ Qwen 1.5B - Will OOM (Out of Memory)
- ❌ Qwen 3B - Will OOM

**Configuration adjustments for Colab Free:**
```yaml
training:
  batch_size: 2          # Reduce from 4
  gradient_accumulation_steps: 8  # Increase from 4

grpo:
  num_generations: 4     # Reduce from 8

entropy:
  num_samples: 4         # Reduce from 8
```

### Time Limits

**Colab Free**: ~12 hours max, may disconnect randomly
- **Solution**: Save checkpoints to Google Drive frequently
- Set `save_every: 500` in config
- Point `checkpoint_dir` to `/content/drive/MyDrive/AECRL/checkpoints`

**Colab Pro**: ~24 hours max
- Better for full training runs

### Disconnection Risk

If Colab disconnects, you'll lose progress **unless** you:
1. ✅ Save checkpoints to Google Drive (not `/content/`)
2. ✅ Use Weights & Biases for tracking
3. ✅ Enable auto-checkpointing

## 📋 Colab-Optimized Config

Save this as `configs/colab_config.yaml`:

```yaml
model:
  name: "Qwen/Qwen2.5-0.5B-Instruct"
  use_lora: true

training:
  num_epochs: 2              # Reduced for time limits
  batch_size: 2              # Smaller for memory
  gradient_accumulation_steps: 8

grpo:
  num_generations: 4         # Faster training

entropy:
  num_samples: 4             # Faster entropy computation

curriculum:
  update_frequency: 250      # More frequent updates
  subset_size: 100           # Smaller subsets

output:
  checkpoint_dir: "/content/drive/MyDrive/AECRL/checkpoints"
  save_every: 500            # Save frequently!
  save_total_limit: 2        # Keep only 2 checkpoints
```

## 🎓 Training Strategies for Colab

### Strategy 1: Fast Iteration (Recommended for First Time)
```bash
# Skip entropy init, small dataset, 2-3 hours
!python scripts/train.py \
    --config configs/colab_config.yaml \
    --max_train_samples 1000 \
    --skip_entropy_init
```

### Strategy 2: Medium Training (Best Performance/Time Tradeoff)
```bash
# Skip entropy init, full dataset, 4-5 hours
!python scripts/train.py \
    --config configs/colab_config.yaml \
    --skip_entropy_init
```

### Strategy 3: Full Training (Best Results)
```bash
# Full training with entropy, 6-8 hours
!python scripts/train.py \
    --config configs/colab_config.yaml
```

## 🔍 Monitoring Training

### Option 1: Weights & Biases (Recommended)
```python
import wandb
wandb.login()  # Enter your API key
```

Then view at: `https://wandb.ai/your-username/aecrl-colab`

**Benefits**: Track progress even if Colab disconnects!

### Option 2: Console Output
```python
# Check GPU usage
!watch -n 5 nvidia-smi

# View training logs
!tail -f /content/drive/MyDrive/AECRL/checkpoints/training.log
```

## 💾 Saving and Loading Checkpoints

### Auto-save during training
Checkpoints are saved every 500 steps to Google Drive:
```
/content/drive/MyDrive/AECRL/checkpoints/
├── checkpoint-epoch-1/
│   ├── adapter_model.bin
│   └── curriculum_state.json
└── final_model/
```

### Manual save (if needed)
```python
# In your training script or notebook
model.save_pretrained("/content/drive/MyDrive/AECRL/my_checkpoint")
```

### Resume training (after disconnect)
```python
!python scripts/train.py \
    --config configs/base_config.yaml \
    --resume_from /content/drive/MyDrive/AECRL/checkpoints/checkpoint-epoch-1 \
    --output_dir /content/drive/MyDrive/AECRL/checkpoints
```

## 🧪 TPU (Experimental)

AECRL can run on Colab TPU via PyTorch/XLA, but generation-heavy RL workloads can be slower than a good GPU. Start with a small smoke run first.

### 1) Enable TPU runtime
`Runtime → Change runtime type → TPU`

### 2) Install PyTorch/XLA (version must match your torch)
```bash
%env PJRT_DEVICE=TPU
%env USE_TF=0
!pip install -q torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
!pip install -q -r requirements.txt
!pip install -q -e .
```

### 3) Run a small TPU sanity check
```bash
!python scripts/train.py \
  --config configs/smoke_cpu.yaml \
  --device tpu \
  --dataset gsm8k \
  --max_train_samples 10 \
  --skip_entropy_init \
  --no_wandb \
  --output_dir /content/drive/MyDrive/AECRL/checkpoints_tpu_smoke
```

If that works, scale up gradually (increase samples, switch config/model), and keep `use_lora: false` initially for fewer moving parts.
## 🐛 Common Issues and Solutions

### 1. Out of Memory (OOM)
```
RuntimeError: CUDA out of memory
```

**Solutions:**
- Reduce `batch_size` to 1
- Reduce `num_generations` to 2
- Use `--skip_entropy_init`
- Restart runtime and clear outputs

### 2. Slow Entropy Computation
```
Computing initial entropy... (takes 1-2 hours)
```

**Solutions:**
- Use `--skip_entropy_init` flag
- Reduce `num_samples` to 2 or 4
- Use smaller `max_train_samples` for testing

### 3. Session Disconnected
```
Your session crashed after using all available RAM
```

**Solutions:**
- Check if checkpoints saved to Drive
- Restart runtime
- Reduce memory usage (see OOM solutions)
- Consider Colab Pro

### 4. Slow Download Speeds
```
Downloading model... (stuck at 0%)
```

**Solutions:**
- Wait patiently (HuggingFace downloads can be slow)
- Use smaller model first
- Check internet connection

### 5. Import Errors
```
ModuleNotFoundError: No module named 'src'
```

**Solutions:**
```bash
!pip install -e .
# Or add to path manually:
import sys
sys.path.append('/content/aecrl')
```

## 📊 Performance Expectations

| Configuration | Time | GSM8K Accuracy | Notes |
|--------------|------|----------------|-------|
| Quick test (100 samples) | 10 min | N/A | Just for testing |
| Fast (1K samples, no entropy) | 2-3 hrs | ~45-50% | Good for iteration |
| Medium (full, no entropy) | 4-5 hrs | ~55-58% | Good balance |
| Full (with entropy) | 6-8 hrs | ~58-62% | Best results |

**Note**: Full training on better hardware (RTX 4090) achieves ~62-65%

## 🎯 Recommended Workflow

### First Time (Testing):
1. ✅ Start with quick test (100 samples)
2. ✅ Verify everything works
3. ✅ Check checkpoints save to Drive

### Second Run (Real Training):
1. ✅ Use medium config (skip entropy init)
2. ✅ Enable wandb tracking
3. ✅ Let it run for 4-5 hours
4. ✅ Evaluate results

### Production Run (Best Results):
1. ✅ Upgrade to Colab Pro (optional)
2. ✅ Use full training with entropy
3. ✅ Enable all monitoring
4. ✅ Plan for 6-8 hours

## 📱 Preventing Disconnections

### Browser Settings:
1. Keep Colab tab active
2. Disable browser sleep/suspend
3. Use Chrome (most stable)

### Code Solutions:
```python
# Keep session alive (add to notebook)
import time
from IPython.display import clear_output

def keep_alive():
    while True:
        time.sleep(300)  # Every 5 minutes
        clear_output()
        print("Still training... ⏳")

# Run in background (in a separate cell)
# keep_alive()  # Uncomment to use
```

### Best Solution:
Use **Colab Pro** for background execution:
- Sessions continue even if you close browser
- Longer runtime limits
- Better GPUs

## 🎁 Pre-configured Colab Notebook

We've created a ready-to-use notebook: `notebooks/AECRL_Colab_Training.ipynb`

**To use:**
1. Upload to Google Colab
2. Runtime → Change runtime type → GPU
3. Run all cells
4. Wait 6-8 hours
5. Download trained model from Drive

## 📚 Additional Resources

- **Full Documentation**: [README.md](README.md)
- **Quick Start**: [QUICKSTART.md](QUICKSTART.md)
- **Colab Notebook**: [notebooks/AECRL_Colab_Training.ipynb](notebooks/AECRL_Colab_Training.ipynb)
- **Configuration**: [configs/](configs/)

## ✅ Checklist Before Training

- [ ] GPU enabled (Runtime → Change runtime type)
- [ ] Google Drive mounted
- [ ] Checkpoint dir points to Drive
- [ ] Config optimized for Colab (batch_size=2, etc.)
- [ ] Wandb configured (optional but recommended)
- [ ] Quick test completed successfully
- [ ] Plan for 6-8 hours of training time

---

**Bottom Line**: Yes, Colab works great for AECRL! Use Qwen 0.5B, save to Google Drive, and expect 6-8 hours for full training. Start with a quick test first! 🚀
