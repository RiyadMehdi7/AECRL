"""
Lightweight GRPO config used by AECRL.

The project originally imported `GRPOConfig` from `trl`, but we only use it as a
simple container of hyperparameters. Keeping a local config avoids runtime
issues when optional `trl` dependencies (e.g. vLLM/protobuf stacks) are not
compatible with the current environment.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GRPOConfig:
    # Output/checkpointing
    output_dir: str = "./checkpoints"
    save_steps: int = 1000
    save_total_limit: Optional[int] = 3

    # Training loop
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    bf16: bool = False

    # Logging
    logging_steps: int = 10
    report_to: List[str] = field(default_factory=list)

    # GRPO specifics
    num_generations: int = 4
    max_completion_length: int = 256
    max_prompt_length: int = 256
    temperature: float = 0.7
    beta: float = 0.04  # KL penalty coefficient

