#!/usr/bin/env python3
"""
Main Training Script for AECRL

This script implements the complete AECRL training pipeline:
1. Load and format datasets
2. Initialize model with LoRA
3. Compute initial semantic entropy scores
4. Initialize adaptive curriculum scheduler
5. Train with GRPO and entropy regularization
6. Periodically re-estimate entropy and update curriculum
7. Evaluate and save checkpoints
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

import argparse
import sys
from pathlib import Path
from omegaconf import OmegaConf
import torch
import random
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import get_device
from src.entropy import SemanticEntropyEstimator
from src.curriculum import AdaptiveCurriculumScheduler, CurriculumConfig
from src.rewards import combined_reward
from src.data.datasets import load_gsm8k_dataset, load_math_dataset, create_mixed_dataset
from src.data.preprocessing import format_dataset
from src.training.grpo_wrapper import AECRLTrainer, AECRLTrainingConfig
from src.training.grpo_config import GRPOConfig


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train AECRL model")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/base_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Override model name from config"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "math", "mixed"],
        help="Dataset to train on"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable wandb logging"
    )
    parser.add_argument(
        "--skip_entropy_init",
        action="store_true",
        help="Skip initial entropy computation (for debugging)"
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Max training samples (for debugging)"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "tpu", "xla"],
        help="Device to use (auto/cpu/cuda/tpu)"
    )

    return parser.parse_args()


def main():
    """Main training entry point."""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = OmegaConf.load(args.config)

    # Override config with args if provided
    if args.model_name:
        config.model.name = args.model_name
    if args.output_dir:
        config.output.checkpoint_dir = args.output_dir

    print("\n" + "="*60)
    print("AECRL Training Configuration")
    print("="*60)
    print(OmegaConf.to_yaml(config))
    print("="*60 + "\n")

    # Initialize wandb
    if config.logging.use_wandb and not args.no_wandb:
        import wandb
        wandb.init(
            project=config.logging.project_name,
            name=config.logging.run_name,
            config=OmegaConf.to_container(config, resolve=True)
        )
        print("Initialized Weights & Biases logging")

    # Set random seed
    torch.manual_seed(config.training.seed)

    device, xm = get_device(args.device)
    print(f"Using device: {device}")

    # Load model and tokenizer
    print(f"\nLoading model: {config.model.name}")
    dtype = torch.bfloat16 if config.training.bf16 else torch.float32
    load_kwargs = dict(
        dtype=dtype,
        trust_remote_code=True,
    )
    if xm is None and device.type == "cuda":
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(config.model.name, **load_kwargs)
    if xm is not None or device.type == "cpu":
        model = model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Apply LoRA if configured
    if config.model.use_lora:
        print("\nApplying LoRA configuration...")
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=config.model.lora_r,
            lora_alpha=config.model.lora_alpha,
            lora_dropout=config.model.lora_dropout,
            target_modules=config.model.target_modules,
            task_type="CAUSAL_LM",
            bias="none"
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Load dataset
    print(f"\nLoading {args.dataset} dataset...")
    if args.dataset == "gsm8k":
        dataset = load_gsm8k_dataset(
            split="train",
            max_samples=args.max_train_samples
        )
    elif args.dataset == "math":
        dataset = load_math_dataset(
            split="train",
            max_samples=args.max_train_samples
        )
    elif args.dataset == "mixed":
        dataset = create_mixed_dataset(
            gsm8k_ratio=0.6,
            math_ratio=0.4,
            total_samples=args.max_train_samples or 10000
        )

    # Format prompts
    model_name_lower = config.model.name.lower()
    if "qwen" in model_name_lower:
        model_type = "qwen"
    elif "llama" in model_name_lower:
        model_type = "llama"
    else:
        model_type = "generic"
    print(f"Formatting prompts for {model_type} model...")
    dataset = format_dataset(dataset, model_type=model_type)

    print(f"Loaded {len(dataset)} training examples")

    # Initialize entropy estimator
    print("\nInitializing semantic entropy estimator...")
    entropy_estimator = SemanticEntropyEstimator(
        model=model,
        tokenizer=tokenizer,
        num_samples=config.entropy.num_samples,
        temperature=config.entropy.sample_temperature
    )

    # Initialize curriculum scheduler
    curriculum_config = CurriculumConfig(
        low_threshold=config.curriculum.low_threshold,
        high_threshold=config.curriculum.high_threshold,
        update_frequency=config.curriculum.update_frequency,
        subset_size=config.curriculum.subset_size,
        initial_easy_weight=config.curriculum.initial_easy_weight,
        final_hard_weight=config.curriculum.final_hard_weight
    )

    scheduler = AdaptiveCurriculumScheduler(
        dataset=dataset,
        config=curriculum_config,
        entropy_estimator=entropy_estimator
    )

    # Compute initial entropy (unless skipped)
    total_steps = (
        len(dataset) // config.training.batch_size *
        config.training.num_epochs
    )

    if not args.skip_entropy_init:
        print("\n" + "="*60)
        print("PHASE 1: Initial Entropy Estimation")
        print("="*60)
        print("This may take some time...")
        scheduler.initialize(total_steps=total_steps)
    else:
        print("\nSkipping initial entropy estimation (using random init)")
        initial_entropies = {task["id"]: random.uniform(0.0, 1.0) for task in dataset}
        scheduler.initialize(total_steps=total_steps, initial_entropies=initial_entropies)

    # Create output directory
    output_dir = Path(config.output.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup GRPO training
    print("\n" + "="*60)
    print("PHASE 2: GRPO Training with Adaptive Curriculum")
    print("="*60)

    grpo_config = GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=config.training.num_epochs,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        max_grad_norm=config.training.max_grad_norm,
        warmup_ratio=config.training.warmup_ratio,
        bf16=config.training.bf16,
        logging_steps=config.logging.log_every,
        save_steps=config.output.save_every,
        save_total_limit=config.output.save_total_limit,
        report_to=["wandb"] if (config.logging.use_wandb and not args.no_wandb) else [],
        # GRPO specific
        num_generations=config.grpo.num_generations,
        max_completion_length=config.grpo.max_completion_length,
        max_prompt_length=config.grpo.max_prompt_length,
        temperature=config.grpo.temperature,
        beta=config.grpo.beta,
    )

    training_config = AECRLTrainingConfig(
        grpo_config=grpo_config,
        entropy_weight=config.regularization.token_entropy_weight,
        reward_function=combined_reward,
        use_curriculum=True,
        curriculum_update_frequency=config.curriculum.update_frequency,
    )

    # Initialize trainer
    trainer = AECRLTrainer(
        model=model,
        tokenizer=tokenizer,
        config=training_config,
        curriculum_scheduler=scheduler,
        total_steps=total_steps,
        xla_model=xm,
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume_from:
        print(f"\nResuming training from {args.resume_from}")
        resume_path = Path(args.resume_from)

        # Load model weights
        if (resume_path / "adapter_model.bin").exists():
            # LoRA checkpoint
            model.load_adapter(str(resume_path))
        else:
            # Full model checkpoint
            model.from_pretrained(str(resume_path))

        # Load trainer state
        trainer_state_path = resume_path / "trainer_state.pt"
        if trainer_state_path.exists():
            trainer.load_checkpoint(str(trainer_state_path))
            start_epoch = trainer.epoch
            print(f"Resumed from epoch {start_epoch}, step {trainer.global_step}")
        else:
            print("Warning: trainer_state.pt not found, starting from scratch with loaded weights")

    # Training loop
    print("\nStarting training...")
    print(f"Total steps: {total_steps}")
    print(f"Checkpoints will be saved to: {output_dir}")

    try:
        # Training loop
        for epoch in range(start_epoch, config.training.num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{config.training.num_epochs}")
            print(f"{'='*60}")

            epoch_stats = {
                'total_loss': 0.0,
                'num_batches': 0
            }

            # Sample batches from curriculum
            num_batches = len(dataset) // config.training.batch_size

            for step in range(num_batches):
                # Sample batch from curriculum
                batch_data = scheduler.sample_batch(config.training.batch_size)

                # Extract prompts and ground truths
                prompts = [item['formatted_prompt'] for item in batch_data]
                ground_truths = [item['answer'] for item in batch_data]

                # Tokenize prompts
                batch = tokenizer(
                    prompts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=config.grpo.max_prompt_length
                ).to(device)

                # Perform training step
                metrics = trainer.train_step(batch, ground_truths)

                # Update epoch statistics
                epoch_stats['total_loss'] += metrics['loss']
                epoch_stats['num_batches'] += 1

                # Logging
                if step % config.logging.log_every == 0:
                    stats = trainer.get_statistics()
                    log_str = (
                        f"Step {step}/{num_batches} | "
                        f"Loss: {metrics['loss']:.4f} | "
                        f"Reward: {metrics['avg_reward']:.4f} | "
                        f"LR: {metrics['learning_rate']:.2e}"
                    )
                    print(log_str)

                    # WandB logging
                    if config.logging.use_wandb and not args.no_wandb:
                        import wandb
                        log_dict = {
                            'train/loss': metrics['loss'],
                            'train/policy_loss': metrics['policy_loss'],
                            'train/kl_loss': metrics['kl_loss'],
                            'train/entropy_loss': metrics['entropy_loss'],
                            'train/reward': metrics['avg_reward'],
                            'train/learning_rate': metrics['learning_rate'],
                            'train/step': trainer.global_step,
                            'train/epoch': epoch + 1,
                            **{f'curriculum/{k}': v for k, v in stats.get('curriculum_weights', {}).items()},
                            **{f'bucket/{k}': v for k, v in stats.get('bucket_sizes', {}).items()},
                        }

                        # Log sample predictions every N steps (Phase 5 enhancement)
                        if step % (config.logging.log_every * 10) == 0 and len(batch_data) > 0:
                            sample_prompt = prompts[0]
                            sample_gt = ground_truths[0]

                            # Generate prediction for first sample
                            with torch.no_grad():
                                sample_input = tokenizer(
                                sample_prompt,
                                return_tensors='pt',
                                truncation=True,
                                max_length=config.grpo.max_prompt_length
                                ).to(device)

                                sample_output = model.generate(
                                    **sample_input,
                                    max_new_tokens=config.grpo.max_completion_length,
                                    temperature=0.7,
                                    do_sample=True,
                                    pad_token_id=tokenizer.pad_token_id
                                )

                                prediction = tokenizer.decode(
                                    sample_output[0][len(sample_input['input_ids'][0]):],
                                    skip_special_tokens=True
                                )

                            # Log as WandB table for better visualization
                            log_dict['samples'] = wandb.Table(
                                columns=['Step', 'Prompt', 'Ground Truth', 'Prediction'],
                                data=[[trainer.global_step, sample_prompt[:200], sample_gt, prediction[:200]]]
                            )

                        wandb.log(log_dict)

            # Print epoch summary
            avg_loss = epoch_stats['total_loss'] / max(epoch_stats['num_batches'], 1)
            print(f"\nEpoch {epoch + 1} completed")
            print(f"Average Loss: {avg_loss:.4f}")

            # Save checkpoint
            checkpoint_path = output_dir / f"checkpoint-epoch-{epoch+1}"
            checkpoint_path.mkdir(exist_ok=True)

            # Save model (PEFT adapter if using LoRA)
            model.save_pretrained(checkpoint_path)
            tokenizer.save_pretrained(checkpoint_path)

            # Save trainer state (optimizer, scheduler, training stats)
            trainer.save_checkpoint(checkpoint_path / "trainer_state.pt")

            # Save curriculum state
            scheduler.save_state(checkpoint_path / "curriculum_state.json")

            print(f"Saved checkpoint to {checkpoint_path}")

            # Checkpoint cleanup (Phase 5 enhancement)
            # Keep only the N most recent checkpoints to save disk space
            save_total_limit = getattr(config.output, 'save_total_limit', 3)
            if save_total_limit is not None:
                checkpoints = sorted(
                    [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith('checkpoint-epoch-')],
                    key=lambda x: x.stat().st_mtime
                )

                # Remove old checkpoints
                if len(checkpoints) > save_total_limit:
                    for old_checkpoint in checkpoints[:-save_total_limit]:
                        print(f"Removing old checkpoint: {old_checkpoint}")
                        import shutil
                        shutil.rmtree(old_checkpoint)

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")

    # Final save
    final_path = output_dir / "final_model"
    final_path.mkdir(exist_ok=True)
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    scheduler.save_state(final_path / "curriculum_state.json")
    print(f"\nFinal model saved to {final_path}")

    # Export curriculum history for analysis (Phase 5 enhancement)
    if training_config.use_curriculum:
        print("\nExporting curriculum history for analysis...")
        history_path = output_dir / "curriculum_history.json"
        scheduler.export_history(str(history_path))
        print(f"Curriculum history saved to {history_path}")
        print(f"Use: python scripts/analyze_curriculum.py --history {history_path}")

    # Finish wandb
    if config.logging.use_wandb and not args.no_wandb:
        import wandb
        wandb.finish()

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
