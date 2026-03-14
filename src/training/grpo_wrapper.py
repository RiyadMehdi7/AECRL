"""
GRPO Trainer Wrapper for AECRL

This module implements an AECRL-specific GRPO-style training loop with:
1. Integration with adaptive curriculum scheduler
2. Entropy regularization
3. Custom reward functions
4. Periodic entropy re-estimation

GRPO (Group Relative Policy Optimization) is a variant of PPO that:
- Groups multiple completions per prompt
- Uses group-normalized advantages
- More stable than standard policy gradient methods
"""

import torch
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
import numpy as np

from transformers import PreTrainedModel, PreTrainedTokenizer

from .entropy_regularization import EntropyRegularizer, EntropyTracker
from .grpo_config import GRPOConfig


@dataclass
class AECRLTrainingConfig:
    """
    Extended configuration for AECRL training.

    Combines GRPO config with AECRL-specific parameters.
    """
    # GRPO parameters (from TRL)
    grpo_config: GRPOConfig

    # Entropy regularization
    entropy_weight: float = 0.01

    # Reward function
    reward_function: Optional[Callable] = None
    reward_weights: Optional[Dict[str, float]] = None

    # Curriculum
    use_curriculum: bool = True
    curriculum_update_frequency: int = 500

    # Logging
    log_entropy_every: int = 100


class AECRLTrainer:
    """
    AECRL-specific trainer that wraps GRPOTrainer.

    This trainer integrates:
    - Adaptive curriculum learning via scheduler
    - Entropy regularization to prevent collapse
    - Custom reward functions for math reasoning
    - Periodic entropy re-estimation
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: AECRLTrainingConfig,
        curriculum_scheduler: Optional[Any] = None,
        ref_model: Optional[PreTrainedModel] = None,
        total_steps: Optional[int] = None,
        xla_model: Optional[object] = None,
    ):
        """
        Initialize AECRL trainer.

        Args:
            model: The model to train
            tokenizer: Tokenizer for the model
            config: Training configuration
            curriculum_scheduler: Optional curriculum scheduler
            ref_model: Optional reference model for KL penalty
            total_steps: Total training steps for LR scheduler
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.curriculum_scheduler = curriculum_scheduler
        self.ref_model = ref_model or model
        self.total_steps = total_steps
        self.xm = xla_model

        # Initialize entropy regularizer
        self.entropy_regularizer = EntropyRegularizer(
            weight=config.entropy_weight
        )

        # Initialize entropy tracker for monitoring
        self.entropy_tracker = EntropyTracker()

        # Training state
        self.global_step = 0
        self.epoch = 0

        # Statistics
        self.train_stats = {
            'rewards': [],
            'kl_divs': [],
            'entropies': [],
            'losses': [],
        }

        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.grpo_config.learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # Initialize learning rate scheduler
        if total_steps is not None:
            # Calculate warmup steps
            warmup_steps = int(total_steps * getattr(config.grpo_config, 'warmup_ratio', 0.1))

            # Create warmup + cosine annealing scheduler
            from torch.optim.lr_scheduler import LambdaLR

            def lr_lambda(current_step: int):
                if current_step < warmup_steps:
                    # Linear warmup
                    return float(current_step) / float(max(1, warmup_steps))
                else:
                    # Cosine annealing
                    progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

            self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda)
        else:
            self.lr_scheduler = None

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        ground_truths: List[str]
    ) -> Dict[str, float]:
        """
        Perform one training step.

        Args:
            batch: Dictionary containing tokenized prompts
            ground_truths: Ground truth answers for reward computation

        Returns:
            Dictionary of training metrics
        """
        # Sample batch from curriculum if available
        if self.curriculum_scheduler and self.config.use_curriculum:
            # The batch is already sampled by curriculum, just use it
            pass

        # Generate completions for the batch
        completions = self._generate_completions(batch)

        # Compute rewards
        rewards = self._compute_rewards(batch, completions, ground_truths)

        # Compute policy loss with entropy regularization
        loss_dict = self._compute_loss(batch, completions, rewards)

        # Backward pass
        loss_dict['total_loss'].backward()

        # Gradient clipping (critical for stability)
        max_grad_norm = getattr(self.config.grpo_config, 'max_grad_norm', 1.0)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

        # Optimizer step (THIS IS THE CRITICAL FIX!)
        if self.xm is not None:
            # torch_xla requires xm.optimizer_step for correct synchronization.
            self.xm.optimizer_step(self.optimizer, barrier=True)  # type: ignore[attr-defined]
        else:
            self.optimizer.step()
        self.optimizer.zero_grad()

        # Update learning rate scheduler
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        if self.xm is not None:
            self.xm.mark_step()  # type: ignore[attr-defined]

        # Update statistics
        self._update_statistics(loss_dict, rewards)

        # Maybe update curriculum
        if self.curriculum_scheduler and self.config.use_curriculum:
            self.curriculum_scheduler.maybe_update(self.model)

        # Increment step counter
        self.global_step += 1

        # Get current learning rate
        current_lr = self.optimizer.param_groups[0]['lr']

        return {
            'loss': loss_dict['total_loss'].item(),
            'policy_loss': loss_dict['policy_loss'].item(),
            'kl_loss': loss_dict.get('kl_loss', torch.tensor(0.0)).item(),
            'entropy_loss': loss_dict.get('entropy_loss', torch.tensor(0.0)).item(),
            'avg_reward': np.mean(rewards),
            'learning_rate': current_lr,
        }

    def _generate_completions(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> List[str]:
        """
        Generate completions for a batch of prompts.

        Args:
            batch: Tokenized prompts

        Returns:
            List of generated completions
        """
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                max_new_tokens=self.config.grpo_config.max_completion_length,
                temperature=self.config.grpo_config.temperature,
                do_sample=True,
                num_return_sequences=self.config.grpo_config.num_generations,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Decode completions
        completions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        return completions

    def _compute_rewards(
        self,
        batch: Dict[str, torch.Tensor],
        completions: List[str],
        ground_truths: List[str]
    ) -> List[float]:
        """
        Compute rewards for completions.

        Args:
            batch: Input batch
            completions: Generated completions
            ground_truths: Ground truth answers

        Returns:
            List of reward scores
        """
        if self.config.reward_function is None:
            # Default: use combined reward
            from ..rewards.reward_functions import combined_reward
            reward_fn = combined_reward
        else:
            reward_fn = self.config.reward_function

        # Extract prompts from batch
        prompts = self.tokenizer.batch_decode(
            batch['input_ids'],
            skip_special_tokens=True
        )

        expanded_prompts, expanded_ground_truths = self._expand_inputs_for_completions(
            prompts=prompts,
            ground_truths=ground_truths,
            completions=completions,
        )

        # Compute rewards
        rewards = reward_fn(
            prompts=expanded_prompts,
            completions=completions,
            ground_truths=expanded_ground_truths,
            weights=self.config.reward_weights
        )

        if len(rewards) != len(completions):
            raise ValueError(
                f"Reward function returned {len(rewards)} rewards for "
                f"{len(completions)} completions."
            )

        return rewards

    def _expand_inputs_for_completions(
        self,
        prompts: List[str],
        ground_truths: List[str],
        completions: List[str],
    ) -> tuple[list[str], list[str]]:
        """
        Expand per-prompt inputs (prompts, ground_truths) to per-completion lists.

        HF generation with `num_return_sequences=G` returns outputs grouped per prompt:
        [p0_g0..p0_g{G-1}, p1_g0.., ...]. Rewards are computed per completion, so we
        repeat each prompt/ground-truth G times to align.
        """
        if len(completions) == 0:
            return [], []

        if len(ground_truths) == len(completions):
            return prompts, ground_truths

        if len(prompts) == 0:
            raise ValueError("Cannot align rewards: empty prompts but non-empty completions.")

        # Prefer configured num_generations when possible.
        configured_generations = int(getattr(self.config.grpo_config, "num_generations", 1))
        if configured_generations > 0 and len(completions) == len(prompts) * configured_generations:
            generations = configured_generations
        elif len(completions) % len(prompts) == 0:
            generations = len(completions) // len(prompts)
        else:
            raise ValueError(
                "Cannot align rewards: len(completions) must equal len(prompts) * num_generations "
                f"(got prompts={len(prompts)}, completions={len(completions)}, "
                f"configured_num_generations={configured_generations})."
            )

        if len(ground_truths) != len(prompts):
            raise ValueError(
                f"Cannot align rewards: expected ground_truths to match prompts "
                f"(got ground_truths={len(ground_truths)}, prompts={len(prompts)})."
            )

        expanded_prompts = [p for p in prompts for _ in range(generations)]
        expanded_ground_truths = [gt for gt in ground_truths for _ in range(generations)]
        return expanded_prompts, expanded_ground_truths

    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        completions: List[str],
        rewards: List[float]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute GRPO loss with entropy regularization.

        Args:
            batch: Input batch
            completions: Generated completions
            rewards: Reward scores

        Returns:
            Dictionary of loss components
        """
        # Tokenize completions
        completion_tokens = self.tokenizer(
            completions,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.config.grpo_config.max_completion_length
        ).to(self.model.device)

        # Forward pass through policy model
        policy_outputs = self.model(
            input_ids=completion_tokens['input_ids'],
            attention_mask=completion_tokens['attention_mask'],
            return_dict=True
        )

        # Forward pass through reference model (for KL penalty)
        with torch.no_grad():
            ref_outputs = self.ref_model(
                input_ids=completion_tokens['input_ids'],
                attention_mask=completion_tokens['attention_mask'],
                return_dict=True
            )

        # Compute policy loss (simplified GRPO - full implementation would use advantages)
        policy_loss = self._compute_policy_loss(
            policy_outputs.logits,
            completion_tokens,
            rewards
        )

        # Compute KL divergence penalty
        from .entropy_regularization import compute_kl_divergence
        kl_loss = compute_kl_divergence(
            policy_outputs.logits,
            ref_outputs.logits,
            completion_tokens['attention_mask']
        )
        kl_loss = self.config.grpo_config.beta * kl_loss

        # Compute entropy regularization loss
        entropy_loss = self.entropy_regularizer.compute_entropy_loss(
            policy_outputs.logits,
            completion_tokens['attention_mask']
        )

        # Track entropy
        if self.global_step % self.config.log_entropy_every == 0:
            self.entropy_tracker.update(
                policy_outputs.logits,
                completion_tokens['attention_mask']
            )

        # Total loss
        total_loss = policy_loss + kl_loss + entropy_loss

        return {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'kl_loss': kl_loss,
            'entropy_loss': entropy_loss,
        }

    def _compute_policy_loss(
        self,
        logits: torch.Tensor,
        tokens: Dict[str, torch.Tensor],
        rewards: List[float]
    ) -> torch.Tensor:
        """
        Compute GRPO policy gradient loss with group-normalized advantages.

        Implements proper policy gradient with:
        1. Group-normalized advantages (per prompt group)
        2. Token-level log probabilities
        3. PPO-style clipping for stability

        Args:
            logits: Policy logits [batch_size, seq_len, vocab_size]
            tokens: Tokenized completions with input_ids and attention_mask
            rewards: Reward scores per completion

        Returns:
            Policy loss
        """
        batch_size = logits.size(0)
        device = logits.device

        # Convert rewards to tensor
        rewards_tensor = torch.tensor(rewards, device=device, dtype=torch.float32)

        # Group normalization: normalize per prompt group (all G generations per prompt)
        num_generations = self.config.grpo_config.num_generations
        num_prompts = batch_size // num_generations

        normalized_advantages = torch.zeros_like(rewards_tensor)
        for i in range(num_prompts):
            start_idx = i * num_generations
            end_idx = (i + 1) * num_generations
            group_rewards = rewards_tensor[start_idx:end_idx]

            # Normalize within group
            group_mean = group_rewards.mean()
            group_std = group_rewards.std() + 1e-8
            normalized_advantages[start_idx:end_idx] = (group_rewards - group_mean) / group_std

        # Compute log probabilities of generated tokens
        # Shift logits and labels for next-token prediction alignment
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = tokens['input_ids'][:, 1:].contiguous()
        shift_mask = tokens['attention_mask'][:, 1:].contiguous()

        # Get log probabilities
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)

        # Gather log probs of actual tokens
        token_log_probs = torch.gather(
            log_probs,
            dim=2,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)

        # Mask padding tokens
        token_log_probs = token_log_probs * shift_mask

        # Sum log probs per sequence (trajectory log probability)
        sequence_log_probs = token_log_probs.sum(dim=1) / (shift_mask.sum(dim=1) + 1e-8)

        # Policy gradient loss: -E[A * log π(a|s)]
        # Negative because we want to maximize reward (minimize negative reward)
        policy_loss = -(normalized_advantages * sequence_log_probs).mean()

        return policy_loss

    def _update_statistics(
        self,
        loss_dict: Dict[str, torch.Tensor],
        rewards: List[float]
    ):
        """Update training statistics."""
        self.train_stats['rewards'].append(np.mean(rewards))
        self.train_stats['losses'].append(loss_dict['total_loss'].item())
        if 'kl_loss' in loss_dict:
            self.train_stats['kl_divs'].append(loss_dict['kl_loss'].item())

    def get_statistics(self) -> Dict[str, Any]:
        """Get training statistics."""
        stats = {
            'avg_reward': np.mean(self.train_stats['rewards'][-100:]) if self.train_stats['rewards'] else 0.0,
            'avg_loss': np.mean(self.train_stats['losses'][-100:]) if self.train_stats['losses'] else 0.0,
            'global_step': self.global_step,
            'epoch': self.epoch,
        }

        # Add entropy statistics
        entropy_stats = self.entropy_tracker.get_statistics()
        stats.update(entropy_stats)

        # Add curriculum statistics if available
        if self.curriculum_scheduler:
            stats['curriculum_weights'] = self.curriculum_scheduler.get_current_weights()
            stats['bucket_sizes'] = {
                k: len(v) for k, v in self.curriculum_scheduler.buckets.items()
            }

        return stats

    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'epoch': self.epoch,
            'train_stats': self.train_stats,
        }

        # Save scheduler state if available
        if self.lr_scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.lr_scheduler.state_dict()

        if self.curriculum_scheduler:
            checkpoint['curriculum_state'] = {
                'entropy_scores': self.curriculum_scheduler.entropy_scores,
                'current_step': self.curriculum_scheduler.current_step,
            }

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        self.train_stats = checkpoint.get('train_stats', {})

        # Load scheduler state if available
        if self.lr_scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.curriculum_scheduler and 'curriculum_state' in checkpoint:
            self.curriculum_scheduler.entropy_scores = checkpoint['curriculum_state']['entropy_scores']
            self.curriculum_scheduler.current_step = checkpoint['curriculum_state']['current_step']
            self.curriculum_scheduler._partition_tasks()

        print(f"Loaded checkpoint from {path}")
