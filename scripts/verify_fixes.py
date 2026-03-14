#!/usr/bin/env python3
"""
Verification Script for Phase 1 Fixes

This script verifies that the GRPO training loop fixes are working correctly.
Run this after installing all dependencies.
"""

import os
# Keep Hugging Face caches inside the repo by default (avoids permission issues
# in sandboxed environments and keeps runs self-contained).
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
_HF_HOME = _REPO_ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(_HF_HOME / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(_HF_HOME / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# Prevent optional TensorFlow imports in mixed environments.
os.environ.setdefault("USE_TF", "0")

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.training.grpo_config import GRPOConfig

from src.training.grpo_wrapper import AECRLTrainer, AECRLTrainingConfig
from src.rewards import combined_reward
from src.utils import get_device

def main():
    print("="*60)
    print("AECRL Phase 1 Fix Verification")
    print("="*60)

    # Test 1: Verify imports
    print("\n1. Testing imports...")
    try:
        from src.training.grpo_wrapper import AECRLTrainer, AECRLTrainingConfig
        from src.curriculum.scheduler import AdaptiveCurriculumScheduler
        print("   ✓ All imports successful")
    except Exception as e:
        print(f"   ✗ Import failed: {e}")
        return False

    # Test 2: Verify optimizer exists
    print("\n2. Testing optimizer initialization...")
    try:
        device, xm = get_device("auto")
        # Create minimal model
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct",
            torch_dtype=torch.bfloat16,
            device_map="auto" if device.type == "cuda" and xm is None else None
        )
        if xm is not None or device.type == "cpu":
            model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Create trainer config
        grpo_config = GRPOConfig(
            output_dir="./test_output",
            learning_rate=1e-5,
            num_generations=4,
            max_completion_length=128,
            max_prompt_length=128,
            temperature=0.7,
            beta=0.04,
        )

        training_config = AECRLTrainingConfig(
            grpo_config=grpo_config,
            entropy_weight=0.01,
            reward_function=combined_reward,
        )

        # Initialize trainer
        trainer = AECRLTrainer(
            model=model,
            tokenizer=tokenizer,
            config=training_config,
            total_steps=100,
            xla_model=xm,
        )

        # Verify optimizer exists
        assert hasattr(trainer, 'optimizer'), "Trainer has no optimizer!"
        assert trainer.optimizer is not None, "Optimizer is None!"
        print(f"   ✓ Optimizer created: {type(trainer.optimizer).__name__}")

        # Verify LR scheduler exists
        assert hasattr(trainer, 'lr_scheduler'), "Trainer has no lr_scheduler!"
        assert trainer.lr_scheduler is not None, "LR scheduler is None!"
        print(f"   ✓ LR Scheduler created: {type(trainer.lr_scheduler).__name__}")

    except Exception as e:
        print(f"   ✗ Optimizer test failed: {e}")
        return False

    # Test 3: Verify train_step updates weights
    print("\n3. Testing weight updates...")
    try:
        # Store initial weights
        initial_weights = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                initial_weights[name] = param.clone().detach()

        # Create dummy batch
        prompts = ["What is 2+2?"] * 2
        batch = tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)

        ground_truths = ["4", "4"]

        # Perform one training step
        print("   Running one training step...")
        metrics = trainer.train_step(batch, ground_truths)

        # Check if weights changed
        weights_changed = False
        for name, param in model.named_parameters():
            if param.requires_grad and name in initial_weights:
                if not torch.equal(param, initial_weights[name]):
                    weights_changed = True
                    break

        if weights_changed:
            print("   ✓ Weights were updated!")
        else:
            print("   ✗ WARNING: Weights were NOT updated!")
            return False

        # Verify metrics returned
        required_metrics = ['loss', 'policy_loss', 'avg_reward', 'learning_rate']
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
        print(f"   ✓ All metrics returned: {list(metrics.keys())}")

        # Verify loss is computed
        assert isinstance(metrics['loss'], float), "Loss is not a float"
        print(f"   ✓ Loss computed: {metrics['loss']:.4f}")

        # Verify learning rate is reasonable
        assert 0 < metrics['learning_rate'] < 1e-3, "Learning rate out of range"
        print(f"   ✓ Learning rate: {metrics['learning_rate']:.2e}")

    except Exception as e:
        print(f"   ✗ Weight update test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test 4: Verify checkpoint save/load
    print("\n4. Testing checkpoint save/load...")
    try:
        import tempfile
        import os

        # Create temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = os.path.join(tmpdir, "test_checkpoint.pt")

            # Save checkpoint
            trainer.save_checkpoint(checkpoint_path)
            assert os.path.exists(checkpoint_path), "Checkpoint file not created"
            print(f"   ✓ Checkpoint saved to {checkpoint_path}")

            # Load checkpoint
            checkpoint = torch.load(checkpoint_path)

            # Verify checkpoint contains required keys
            required_keys = ['model_state_dict', 'optimizer_state_dict', 'global_step', 'epoch']
            for key in required_keys:
                assert key in checkpoint, f"Missing key in checkpoint: {key}"
            print(f"   ✓ Checkpoint contains all required keys")

            # Verify optimizer state dict is not empty
            assert len(checkpoint['optimizer_state_dict']) > 0, "Optimizer state dict is empty"
            print(f"   ✓ Optimizer state saved")

    except Exception as e:
        print(f"   ✗ Checkpoint test failed: {e}")
        return False

    # All tests passed
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)
    print("\nPhase 1 fixes verified successfully!")
    print("The GRPO training loop is now functional.")
    print("\nNext steps:")
    print("1. Run quick test: python scripts/train.py --max_train_samples 100 --skip_entropy_init --no_wandb")
    print("2. Verify loss decreases over time")
    print("3. Check that checkpoints are saved properly")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
