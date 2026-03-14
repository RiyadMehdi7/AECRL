"""
Baseline Trainers for Comparison with AECRL

Implements:
1. VanillaGRPOTrainer - No curriculum (uniform random sampling)
2. StaticCurriculumTrainer - E2H style (compute difficulty once, cosine schedule)
3. TwoStageCurriculumTrainer - SENT style (easy first, then all tasks)
"""

import random
import math
from typing import Dict, List, Optional, Any
import torch
import numpy as np

from .grpo_wrapper import AECRLTrainer, AECRLTrainingConfig


class VanillaGRPOTrainer(AECRLTrainer):
    """
    Vanilla GRPO without curriculum learning.

    Uniformly samples tasks at random - no difficulty-based ordering.
    """

    def __init__(self, *args, **kwargs):
        """Initialize Vanilla GRPO trainer."""
        # Remove curriculum scheduler if provided
        if 'curriculum_scheduler' in kwargs:
            kwargs['curriculum_scheduler'] = None

        super().__init__(*args, **kwargs)

        # Override config to disable curriculum
        self.config.use_curriculum = False

        print("Initialized VanillaGRPOTrainer (no curriculum)")

    def train_step(self, batch: Dict[str, torch.Tensor], ground_truths: List[str]) -> Dict[str, float]:
        """
        Perform training step without curriculum.

        Note: Batch should already be randomly sampled by the training loop.
        """
        # Just call parent train_step - curriculum is disabled
        return super().train_step(batch, ground_truths)


class StaticCurriculumTrainer(AECRLTrainer):
    """
    Static curriculum with cosine annealing schedule (E2H Reasoner style).

    - Computes difficulty once at initialization
    - Never updates difficulty scores
    - Uses fixed cosine schedule: easy→hard over training
    """

    def __init__(self, *args, **kwargs):
        """Initialize Static Curriculum trainer."""
        super().__init__(*args, **kwargs)

        # Store initial entropy scores (computed by curriculum scheduler)
        if self.curriculum_scheduler is not None:
            self.static_entropy_scores = dict(self.curriculum_scheduler.entropy_scores)
            print(f"Initialized StaticCurriculumTrainer with {len(self.static_entropy_scores)} tasks")
        else:
            raise ValueError("StaticCurriculumTrainer requires a curriculum_scheduler")

    def train_step(self, batch: Dict[str, torch.Tensor], ground_truths: List[str]) -> Dict[str, float]:
        """
        Perform training step with static curriculum.

        Prevents entropy updates - curriculum never adapts.
        """
        # Temporarily disable entropy updates
        original_update_freq = self.curriculum_scheduler.config.update_frequency
        self.curriculum_scheduler.config.update_frequency = float('inf')  # Never update

        # Perform training step
        metrics = super().train_step(batch, ground_truths)

        # Restore original config
        self.curriculum_scheduler.config.update_frequency = original_update_freq

        return metrics

    def get_statistics(self) -> Dict[str, Any]:
        """Get training statistics."""
        stats = super().get_statistics()
        stats['curriculum_type'] = 'static'
        return stats


class TwoStageCurriculumTrainer(AECRLTrainer):
    """
    Two-stage curriculum (SENT style).

    Stage 1 (first 50% of training): Sample only from easy bucket
    Stage 2 (last 50% of training): Sample from all tasks uniformly
    """

    def __init__(self, *args, **kwargs):
        """Initialize Two-Stage Curriculum trainer."""
        super().__init__(*args, **kwargs)

        if self.curriculum_scheduler is None:
            raise ValueError("TwoStageCurriculumTrainer requires a curriculum_scheduler")

        # Get easy tasks (lowest 33% by entropy)
        if not hasattr(self.curriculum_scheduler, 'buckets'):
            raise ValueError("Curriculum scheduler must have buckets initialized")

        self.easy_tasks = list(self.curriculum_scheduler.buckets.get('easy', []))

        print(f"Initialized TwoStageCurriculumTrainer")
        print(f"  Easy tasks: {len(self.easy_tasks)}")
        print(f"  Total steps: {self.total_steps}")
        print(f"  Stage 1 (easy only): steps 0-{self.total_steps//2}")
        print(f"  Stage 2 (all tasks): steps {self.total_steps//2}-{self.total_steps}")

    def sample_batch(self, batch_size: int) -> List[dict]:
        """
        Sample batch according to two-stage curriculum.

        Stage 1: Easy tasks only
        Stage 2: All tasks uniformly
        """
        # Determine current stage
        progress = self.global_step / max(self.total_steps, 1)
        in_stage_1 = progress < 0.5

        if in_stage_1:
            # Stage 1: Sample only from easy tasks
            if self.easy_tasks:
                batch = random.choices(self.easy_tasks, k=batch_size)
            else:
                # Fallback: sample from all tasks
                batch = self.curriculum_scheduler.sample_batch(batch_size)
        else:
            # Stage 2: Sample uniformly from all tasks
            batch = random.choices(self.curriculum_scheduler.dataset, k=batch_size)

        return batch

    def train_step(self, batch: Dict[str, torch.Tensor], ground_truths: List[str]) -> Dict[str, float]:
        """
        Perform training step with two-stage curriculum.

        Note: Batch should be sampled using self.sample_batch() before calling this.
        """
        # Disable curriculum updates (we don't need them for two-stage)
        if self.curriculum_scheduler:
            original_use_curriculum = self.config.use_curriculum
            self.config.use_curriculum = False

            metrics = AECRLTrainer.train_step(self, batch, ground_truths)

            self.config.use_curriculum = original_use_curriculum
        else:
            metrics = AECRLTrainer.train_step(self, batch, ground_truths)

        return metrics

    def get_statistics(self) -> Dict[str, Any]:
        """Get training statistics."""
        stats = super().get_statistics()

        # Add stage information
        progress = self.global_step / max(self.total_steps, 1)
        current_stage = 1 if progress < 0.5 else 2

        stats['curriculum_type'] = 'two_stage'
        stats['current_stage'] = current_stage
        stats['stage_progress'] = (progress % 0.5) / 0.5  # Progress within current stage

        return stats
