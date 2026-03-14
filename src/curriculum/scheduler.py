"""
Adaptive Curriculum Scheduler for AECRL

This module implements the adaptive curriculum learning scheduler that:
1. Partitions tasks into difficulty buckets based on semantic entropy
2. Dynamically adjusts sampling weights over training (easy→hard progression)
3. Periodically re-estimates entropy to adapt to model's learning

Key Innovation: The curriculum is self-referential - as the model improves on
certain tasks (entropy decreases), those tasks automatically get promoted to
easier buckets and sampled more frequently.
"""

import math
import random
from typing import Dict, List, Optional, TYPE_CHECKING
import numpy as np

from .config import CurriculumConfig

if TYPE_CHECKING:
    from ..entropy.semantic_entropy import SemanticEntropyEstimator


class AdaptiveCurriculumScheduler:
    """
    Manages adaptive curriculum learning with entropy-based difficulty estimation.

    The scheduler maintains three buckets (easy, medium, hard) and uses cosine
    annealing to transition from easy-heavy to hard-heavy sampling over training.
    """

    def __init__(
        self,
        dataset: List[dict],
        config: CurriculumConfig,
        entropy_estimator: Optional['SemanticEntropyEstimator'] = None
    ):
        """
        Initialize the adaptive curriculum scheduler.

        Args:
            dataset: List of task dictionaries (must have 'id' and 'question' keys)
            config: Curriculum configuration
            entropy_estimator: Optional entropy estimator for re-estimation
        """
        self.dataset = dataset
        self.config = config
        self.entropy_estimator = entropy_estimator

        # Initialize entropy scores dict (task_id -> entropy)
        self.entropy_scores: Dict[str, float] = {}

        # Curriculum buckets
        self.buckets = {
            "easy": [],
            "medium": [],
            "hard": []
        }

        # Training state
        self.current_step = 0
        self.total_steps = 0
        self._initialized = False

        # History tracking for analysis (Phase 5 enhancement)
        self.history = {
            'bucket_sizes': {},  # step -> {easy: N, medium: N, hard: N}
            'task_entropies': {},  # step -> {task_id: entropy}
            'task_buckets': {},  # step -> {task_id: bucket_name}
            'sampling_weights': {},  # step -> {easy: w, medium: w, hard: w}
            'thresholds': {
                'low': config.low_threshold,
                'high': config.high_threshold
            }
        }

    def initialize(
        self,
        total_steps: int,
        initial_entropies: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the curriculum by computing initial entropy scores and partitioning.

        Args:
            total_steps: Total number of training steps
            initial_entropies: Optional pre-computed entropy scores
        """
        self.total_steps = total_steps

        if initial_entropies is not None:
            print("Using pre-computed entropy scores...")
            self.entropy_scores = initial_entropies
        elif self.entropy_estimator is not None:
            print(f"Computing initial entropy scores for {len(self.dataset)} tasks...")
            for i, task in enumerate(self.dataset):
                entropy = self.entropy_estimator.compute_entropy(task["question"])
                self.entropy_scores[task["id"]] = entropy

                if (i + 1) % 100 == 0:
                    print(f"  Processed {i+1}/{len(self.dataset)} tasks")
        else:
            # No entropy estimator or pre-computed scores - use random initialization
            print("WARNING: No entropy estimator provided. Using random entropy scores.")
            for task in self.dataset:
                self.entropy_scores[task["id"]] = random.uniform(0.0, 1.0)

        # Partition tasks into buckets
        self._partition_tasks()
        self._print_bucket_stats()
        self._initialized = True

    def _partition_tasks(self):
        """
        Partition tasks into curriculum buckets based on entropy thresholds.
        """
        self.buckets = {"easy": [], "medium": [], "hard": []}

        for task in self.dataset:
            task_id = task["id"]
            entropy = self.entropy_scores.get(task_id, 0.5)  # Default to medium

            if entropy < self.config.low_threshold:
                self.buckets["easy"].append(task)
                bucket_name = "easy"
            elif entropy < self.config.high_threshold:
                self.buckets["medium"].append(task)
                bucket_name = "medium"
            else:
                self.buckets["hard"].append(task)
                bucket_name = "hard"

        # Record history (Phase 5 enhancement)
        self._record_history()

    def sample_batch(self, batch_size: int) -> List[dict]:
        """
        Sample a batch of tasks according to current curriculum weights.

        Uses cosine annealing to smoothly transition from easy-heavy to hard-heavy:
        - Early training: high weight on easy tasks
        - Late training: high weight on hard tasks

        Args:
            batch_size: Number of tasks to sample

        Returns:
            List of sampled task dictionaries
        """
        if not self._initialized:
            raise RuntimeError("Scheduler not initialized. Call initialize() first.")

        # Compute current weights using cosine annealing
        progress = min(self.current_step / max(self.total_steps, 1), 1.0)

        # Easy weight: starts high, decreases over time
        easy_weight = (
            self.config.initial_easy_weight * (1 + math.cos(math.pi * progress)) / 2
            + 0.1  # Minimum weight of 0.1
        )

        # Hard weight: starts low, increases over time
        hard_weight = (
            self.config.final_hard_weight * (1 - math.cos(math.pi * progress)) / 2
            + 0.1  # Minimum weight of 0.1
        )

        # Medium weight: remainder
        med_weight = max(1.0 - easy_weight - hard_weight, 0.0)

        # Normalize weights
        total_weight = easy_weight + med_weight + hard_weight
        easy_weight /= total_weight
        med_weight /= total_weight
        hard_weight /= total_weight

        # Compute number of samples from each bucket
        n_easy = int(batch_size * easy_weight)
        n_hard = int(batch_size * hard_weight)
        n_med = batch_size - n_easy - n_hard

        # Sample from each bucket
        batch = []

        if self.buckets["easy"] and n_easy > 0:
            batch.extend(
                random.choices(
                    self.buckets["easy"],
                    k=min(n_easy, len(self.buckets["easy"]))
                )
            )

        if self.buckets["medium"] and n_med > 0:
            batch.extend(
                random.choices(
                    self.buckets["medium"],
                    k=min(n_med, len(self.buckets["medium"]))
                )
            )

        if self.buckets["hard"] and n_hard > 0:
            batch.extend(
                random.choices(
                    self.buckets["hard"],
                    k=min(n_hard, len(self.buckets["hard"]))
                )
            )

        # Pad with random samples if needed (can happen if buckets are small)
        while len(batch) < batch_size:
            batch.append(random.choice(self.dataset))

        # Shuffle batch to avoid systematic ordering
        random.shuffle(batch)

        # Increment step counter
        self.current_step += 1

        # Record history periodically (Phase 5 enhancement)
        # Record every 100 steps to avoid excessive memory usage
        if self.current_step % 100 == 0:
            self._record_history()

        return batch[:batch_size]

    def maybe_update(self, model=None):
        """
        Periodically re-estimate entropy scores and re-partition tasks.

        This is the key adaptive mechanism: as the model improves, entropy on
        previously-hard tasks decreases, causing them to move to easier buckets.

        Args:
            model: Optional model for re-estimation (required if entropy_estimator is set)
        """
        if not self._initialized:
            return

        if self.current_step % self.config.update_frequency == 0 and self.current_step > 0:
            print(f"\n{'='*60}")
            print(f"Updating entropy scores at step {self.current_step}...")
            print(f"{'='*60}")

            if self.entropy_estimator is None:
                print("WARNING: No entropy estimator available. Skipping update.")
                return

            # Sample subset to re-estimate (for efficiency)
            subset = random.sample(
                self.dataset,
                min(self.config.subset_size, len(self.dataset))
            )

            # Re-estimate entropy for subset
            old_stats = self._compute_bucket_stats()

            for i, task in enumerate(subset):
                entropy = self.entropy_estimator.compute_entropy(task["question"])
                self.entropy_scores[task["id"]] = entropy

                if (i + 1) % 50 == 0:
                    print(f"  Re-estimated {i+1}/{len(subset)} tasks")

            # Re-partition all tasks based on updated entropy scores
            self._partition_tasks()

            # Print statistics
            new_stats = self._compute_bucket_stats()
            self._print_bucket_changes(old_stats, new_stats)
            self._print_bucket_stats()

    def _compute_bucket_stats(self) -> dict:
        """Compute statistics about current bucket distribution."""
        return {
            "easy": len(self.buckets["easy"]),
            "medium": len(self.buckets["medium"]),
            "hard": len(self.buckets["hard"]),
            "easy_entropy": np.mean([
                self.entropy_scores.get(t["id"], 0.5) for t in self.buckets["easy"]
            ]) if self.buckets["easy"] else 0.0,
            "medium_entropy": np.mean([
                self.entropy_scores.get(t["id"], 0.5) for t in self.buckets["medium"]
            ]) if self.buckets["medium"] else 0.0,
            "hard_entropy": np.mean([
                self.entropy_scores.get(t["id"], 0.5) for t in self.buckets["hard"]
            ]) if self.buckets["hard"] else 0.0,
        }

    def _print_bucket_stats(self):
        """Print current bucket statistics."""
        stats = self._compute_bucket_stats()
        print(f"\nCurriculum Bucket Distribution:")
        print(f"  Easy:   {stats['easy']:4d} tasks (avg entropy: {stats['easy_entropy']:.3f})")
        print(f"  Medium: {stats['medium']:4d} tasks (avg entropy: {stats['medium_entropy']:.3f})")
        print(f"  Hard:   {stats['hard']:4d} tasks (avg entropy: {stats['hard_entropy']:.3f})")
        print(f"  Total:  {sum([stats['easy'], stats['medium'], stats['hard']]):4d} tasks\n")

    def _print_bucket_changes(self, old_stats: dict, new_stats: dict):
        """Print changes in bucket distribution."""
        print(f"\nBucket Changes:")
        print(f"  Easy:   {old_stats['easy']:4d} → {new_stats['easy']:4d} "
              f"({new_stats['easy'] - old_stats['easy']:+d})")
        print(f"  Medium: {old_stats['medium']:4d} → {new_stats['medium']:4d} "
              f"({new_stats['medium'] - old_stats['medium']:+d})")
        print(f"  Hard:   {old_stats['hard']:4d} → {new_stats['hard']:4d} "
              f"({new_stats['hard'] - old_stats['hard']:+d})")

    def get_current_weights(self) -> Dict[str, float]:
        """Get current sampling weights for each bucket."""
        progress = min(self.current_step / max(self.total_steps, 1), 1.0)

        easy_weight = (
            self.config.initial_easy_weight * (1 + math.cos(math.pi * progress)) / 2
            + 0.1
        )
        hard_weight = (
            self.config.final_hard_weight * (1 - math.cos(math.pi * progress)) / 2
            + 0.1
        )
        med_weight = max(1.0 - easy_weight - hard_weight, 0.0)

        # Normalize
        total = easy_weight + med_weight + hard_weight
        return {
            "easy": easy_weight / total,
            "medium": med_weight / total,
            "hard": hard_weight / total,
        }

    def save_state(self, path: str):
        """Save scheduler state to disk."""
        import json

        state = {
            "entropy_scores": self.entropy_scores,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
        }

        with open(path, 'w') as f:
            json.dump(state, f, indent=2)

        print(f"Saved scheduler state to {path}")

    def load_state(self, path: str):
        """Load scheduler state from disk."""
        import json

        with open(path, 'r') as f:
            state = json.load(f)

        self.entropy_scores = state["entropy_scores"]
        self.current_step = state["current_step"]
        self.total_steps = state["total_steps"]

        self._partition_tasks()
        self._initialized = True

        print(f"Loaded scheduler state from {path}")

    def _record_history(self):
        """Record current state to history for later analysis."""
        step_key = str(self.current_step)

        # Record bucket sizes
        self.history['bucket_sizes'][step_key] = {
            'easy': len(self.buckets['easy']),
            'medium': len(self.buckets['medium']),
            'hard': len(self.buckets['hard'])
        }

        # Record task entropies
        self.history['task_entropies'][step_key] = self.entropy_scores.copy()

        # Record task bucket assignments
        task_buckets = {}
        for bucket_name, tasks in self.buckets.items():
            for task in tasks:
                task_buckets[task['id']] = bucket_name
        self.history['task_buckets'][step_key] = task_buckets

        # Record sampling weights
        self.history['sampling_weights'][step_key] = self.get_current_weights()

    def export_history(self, path: str):
        """
        Export complete training history for visualization and analysis.

        Args:
            path: Output path for JSON file
        """
        import json

        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)

        print(f"Exported curriculum history to {path}")
