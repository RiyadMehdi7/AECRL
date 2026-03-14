"""
Curriculum Configuration

Defines the configuration dataclass for the adaptive curriculum scheduler.
"""

from dataclasses import dataclass


@dataclass
class CurriculumConfig:
    """
    Configuration for adaptive curriculum scheduling.

    Attributes:
        low_threshold: Entropy threshold below which tasks are "easy"
        high_threshold: Entropy threshold above which tasks are "hard"
        update_frequency: Number of training steps between entropy re-estimation
        subset_size: Number of tasks to re-estimate during updates
        initial_easy_weight: Initial sampling weight for easy tasks (at step 0)
        final_hard_weight: Final sampling weight for hard tasks (at final step)
    """

    low_threshold: float = 0.3
    high_threshold: float = 0.7
    update_frequency: int = 500
    subset_size: int = 200
    initial_easy_weight: float = 0.6
    final_hard_weight: float = 0.5

    def __post_init__(self):
        """Validate configuration parameters."""
        assert 0.0 <= self.low_threshold < self.high_threshold <= 10.0, \
            "Thresholds must satisfy: 0 <= low < high"
        assert self.update_frequency > 0, "Update frequency must be positive"
        assert self.subset_size > 0, "Subset size must be positive"
        assert 0.0 <= self.initial_easy_weight <= 1.0, \
            "Initial easy weight must be in [0, 1]"
        assert 0.0 <= self.final_hard_weight <= 1.0, \
            "Final hard weight must be in [0, 1]"
