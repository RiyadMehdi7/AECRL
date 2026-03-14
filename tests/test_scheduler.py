"""
Unit tests for Adaptive Curriculum Scheduler
"""

import pytest
from src.curriculum.scheduler import AdaptiveCurriculumScheduler
from src.curriculum.config import CurriculumConfig


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    return [
        {"id": f"task_{i}", "question": f"Problem {i}", "answer": str(i)}
        for i in range(100)
    ]


@pytest.fixture
def curriculum_config():
    """Create a test curriculum configuration."""
    return CurriculumConfig(
        low_threshold=0.3,
        high_threshold=0.7,
        update_frequency=10,
        subset_size=20
    )


def test_scheduler_initialization(sample_dataset, curriculum_config):
    """Test scheduler initialization."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    assert len(scheduler.dataset) == 100
    assert scheduler.config.low_threshold == 0.3
    assert scheduler.config.high_threshold == 0.7
    assert len(scheduler.buckets["easy"]) == 0  # Not initialized yet


def test_initialize_with_random_entropy(sample_dataset, curriculum_config):
    """Test initialization with random entropy scores."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    scheduler.initialize(total_steps=1000)

    # Check that entropy scores are assigned
    assert len(scheduler.entropy_scores) > 0

    # Check that tasks are partitioned
    total_tasks = (
        len(scheduler.buckets["easy"]) +
        len(scheduler.buckets["medium"]) +
        len(scheduler.buckets["hard"])
    )
    assert total_tasks == len(sample_dataset)


def test_initialize_with_precomputed_entropy(sample_dataset, curriculum_config):
    """Test initialization with pre-computed entropy scores."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    # Create mock entropy scores
    initial_entropies = {
        f"task_{i}": 0.2 if i < 30 else (0.5 if i < 70 else 0.9)
        for i in range(100)
    }

    scheduler.initialize(total_steps=1000, initial_entropies=initial_entropies)

    # Check bucket distribution
    assert len(scheduler.buckets["easy"]) == 30  # entropy < 0.3
    assert len(scheduler.buckets["medium"]) == 40  # 0.3 <= entropy < 0.7
    assert len(scheduler.buckets["hard"]) == 30  # entropy >= 0.7


def test_sample_batch(sample_dataset, curriculum_config):
    """Test batch sampling from curriculum."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    # Initialize with mock entropy
    initial_entropies = {f"task_{i}": 0.5 for i in range(100)}
    scheduler.initialize(total_steps=1000, initial_entropies=initial_entropies)

    # Sample batch
    batch = scheduler.sample_batch(batch_size=16)

    assert len(batch) == 16
    assert all("id" in task for task in batch)
    assert all("question" in task for task in batch)


def test_curriculum_progression(sample_dataset, curriculum_config):
    """Test that curriculum weights change over training."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    initial_entropies = {f"task_{i}": 0.5 for i in range(100)}
    scheduler.initialize(total_steps=1000, initial_entropies=initial_entropies)

    # Get weights at beginning
    scheduler.current_step = 0
    weights_early = scheduler.get_current_weights()

    # Get weights at middle
    scheduler.current_step = 500
    weights_mid = scheduler.get_current_weights()

    # Get weights at end
    scheduler.current_step = 1000
    weights_late = scheduler.get_current_weights()

    # Easy weight should decrease over time
    assert weights_early["easy"] > weights_mid["easy"]
    assert weights_mid["easy"] > weights_late["easy"]

    # Hard weight should increase over time
    assert weights_early["hard"] < weights_mid["hard"]
    assert weights_mid["hard"] < weights_late["hard"]


def test_partition_tasks(sample_dataset, curriculum_config):
    """Test task partitioning based on entropy."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    # Set specific entropy scores
    scheduler.entropy_scores = {
        "task_0": 0.1,   # easy
        "task_1": 0.2,   # easy
        "task_2": 0.5,   # medium
        "task_3": 0.6,   # medium
        "task_4": 0.8,   # hard
        "task_5": 0.9,   # hard
    }

    # Use small dataset for this test
    scheduler.dataset = sample_dataset[:6]
    scheduler._partition_tasks()

    assert len(scheduler.buckets["easy"]) == 2
    assert len(scheduler.buckets["medium"]) == 2
    assert len(scheduler.buckets["hard"]) == 2


def test_save_load_state(sample_dataset, curriculum_config, tmp_path):
    """Test saving and loading scheduler state."""
    scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )

    # Initialize
    initial_entropies = {f"task_{i}": float(i) / 100 for i in range(100)}
    scheduler.initialize(total_steps=1000, initial_entropies=initial_entropies)
    scheduler.current_step = 500

    # Save state
    save_path = tmp_path / "scheduler_state.json"
    scheduler.save_state(str(save_path))

    # Create new scheduler and load state
    new_scheduler = AdaptiveCurriculumScheduler(
        dataset=sample_dataset,
        config=curriculum_config
    )
    new_scheduler.load_state(str(save_path))

    # Check state is restored
    assert new_scheduler.current_step == 500
    assert len(new_scheduler.entropy_scores) == 100
    assert new_scheduler.entropy_scores["task_0"] == 0.0


def test_config_validation():
    """Test curriculum config validation."""
    # Valid config
    config = CurriculumConfig(
        low_threshold=0.3,
        high_threshold=0.7
    )
    assert config.low_threshold == 0.3

    # Invalid: low >= high
    with pytest.raises(AssertionError):
        CurriculumConfig(
            low_threshold=0.7,
            high_threshold=0.3
        )

    # Invalid: negative update frequency
    with pytest.raises(AssertionError):
        CurriculumConfig(
            update_frequency=-1
        )
