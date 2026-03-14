"""
Entropy Regularization for GRPO

This module implements token-level entropy regularization to prevent
entropy collapse during RL training. Unlike semantic entropy (which measures
uncertainty over meanings), this computes token-level entropy to encourage
diverse token distributions.

Key Purpose: Prevent the model from becoming overly deterministic during RL,
which can reduce exploration and lead to mode collapse.
"""

import torch
import torch.nn.functional as F
from typing import Optional


class EntropyRegularizer:
    """
    Computes token-level entropy bonus/penalty for RL training.

    The regularization loss is:
        L_entropy = -λ * H_token
    where H_token is the average token-level entropy across the sequence.

    Minimizing this loss (with negative sign) encourages higher entropy.
    """

    def __init__(self, weight: float = 0.01):
        """
        Initialize entropy regularizer.

        Args:
            weight: Regularization coefficient (λ in the paper)
        """
        self.weight = weight

    def compute_entropy_loss(
        self,
        logits: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute token-level entropy loss.

        Args:
            logits: Logits from the model [batch_size, seq_len, vocab_size]
            mask: Optional attention mask [batch_size, seq_len]

        Returns:
            Scalar entropy loss (to be minimized)
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1)

        # Compute token-level entropy: H = -Σ p(x) log p(x)
        token_entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

        # Apply mask if provided
        if mask is not None:
            token_entropy = token_entropy * mask
            avg_entropy = token_entropy.sum() / mask.sum()
        else:
            avg_entropy = token_entropy.mean()

        # Return negative entropy (minimizing this increases entropy)
        return -self.weight * avg_entropy

    def compute_entropy_metric(
        self,
        logits: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> float:
        """
        Compute average token entropy as a metric (for logging).

        Args:
            logits: Logits from the model [batch_size, seq_len, vocab_size]
            mask: Optional attention mask [batch_size, seq_len]

        Returns:
            Average token entropy (higher = more diverse)
        """
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            token_entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

            if mask is not None:
                token_entropy = token_entropy * mask
                avg_entropy = (token_entropy.sum() / mask.sum()).item()
            else:
                avg_entropy = token_entropy.mean().item()

        return avg_entropy


def compute_sequence_entropy(
    model_outputs: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Compute entropy for each sequence in a batch.

    Args:
        model_outputs: Logits from model [batch_size, seq_len, vocab_size]
        attention_mask: Optional mask [batch_size, seq_len]

    Returns:
        Per-sequence entropy [batch_size]
    """
    # Convert logits to probabilities
    probs = F.softmax(model_outputs, dim=-1)

    # Compute token-level entropy
    token_entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

    # Average over sequence length
    if attention_mask is not None:
        # Mask and normalize
        token_entropy = token_entropy * attention_mask
        seq_entropy = token_entropy.sum(dim=1) / attention_mask.sum(dim=1)
    else:
        seq_entropy = token_entropy.mean(dim=1)

    return seq_entropy


def compute_kl_divergence(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Compute KL divergence between policy and reference distributions.

    KL(π_θ || π_ref) = Σ π_θ(a|s) log(π_θ(a|s) / π_ref(a|s))

    Args:
        policy_logits: Logits from policy model [batch_size, seq_len, vocab_size]
        reference_logits: Logits from reference model [batch_size, seq_len, vocab_size]
        mask: Optional attention mask [batch_size, seq_len]

    Returns:
        Scalar KL divergence (averaged over batch and sequence)
    """
    # Convert to log probabilities
    policy_log_probs = F.log_softmax(policy_logits, dim=-1)
    reference_log_probs = F.log_softmax(reference_logits, dim=-1)

    # Compute KL divergence per token
    # KL = Σ p * (log p - log q)
    policy_probs = torch.exp(policy_log_probs)
    kl_per_token = torch.sum(
        policy_probs * (policy_log_probs - reference_log_probs),
        dim=-1
    )

    # Apply mask and average
    if mask is not None:
        kl_per_token = kl_per_token * mask
        kl_div = kl_per_token.sum() / mask.sum()
    else:
        kl_div = kl_per_token.mean()

    return kl_div


class EntropyTracker:
    """
    Track entropy statistics during training for analysis.
    """

    def __init__(self):
        """Initialize entropy tracker."""
        self.token_entropies = []
        self.sequence_entropies = []
        self.step_counter = 0

    def update(
        self,
        logits: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ):
        """
        Update entropy statistics.

        Args:
            logits: Model logits [batch_size, seq_len, vocab_size]
            mask: Optional attention mask [batch_size, seq_len]
        """
        with torch.no_grad():
            # Compute token entropy
            probs = F.softmax(logits, dim=-1)
            token_entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

            if mask is not None:
                token_entropy = token_entropy * mask
                avg_token_entropy = (token_entropy.sum() / mask.sum()).item()
            else:
                avg_token_entropy = token_entropy.mean().item()

            self.token_entropies.append(avg_token_entropy)

            # Compute sequence entropy
            seq_entropy = compute_sequence_entropy(logits, mask)
            self.sequence_entropies.append(seq_entropy.mean().item())

            self.step_counter += 1

    def get_statistics(self) -> dict:
        """
        Get entropy statistics.

        Returns:
            Dictionary of entropy statistics
        """
        import numpy as np

        return {
            'avg_token_entropy': np.mean(self.token_entropies) if self.token_entropies else 0.0,
            'avg_sequence_entropy': np.mean(self.sequence_entropies) if self.sequence_entropies else 0.0,
            'token_entropy_std': np.std(self.token_entropies) if self.token_entropies else 0.0,
            'sequence_entropy_std': np.std(self.sequence_entropies) if self.sequence_entropies else 0.0,
            'num_updates': self.step_counter,
        }

    def reset(self):
        """Reset entropy statistics."""
        self.token_entropies = []
        self.sequence_entropies = []
        self.step_counter = 0
