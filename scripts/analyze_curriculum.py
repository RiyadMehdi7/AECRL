#!/usr/bin/env python3
"""
Curriculum Analysis and Visualization Tools

Generates publication-quality plots for analyzing AECRL training dynamics:
- Bucket distribution evolution over time
- Per-task entropy trajectories
- Task transition matrices between buckets
- Learning curves and performance metrics

Usage:
    python scripts/analyze_curriculum.py \
        --history curriculum_history.json \
        --output_dir ./figures \
        --format pdf
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd

# Set publication-quality plotting defaults
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
sns.set_style("whitegrid")


def load_curriculum_history(history_path: str) -> Dict:
    """Load curriculum history from JSON file or WandB export."""
    with open(history_path, 'r') as f:
        data = json.load(f)
    return data


def plot_bucket_distribution(
    history: Dict,
    output_path: Path,
    format: str = 'png'
):
    """
    Plot stacked area chart showing bucket distribution over training.

    Shows how the proportion of tasks in easy/medium/hard buckets evolves.
    """
    steps = sorted([int(s) for s in history.get('bucket_sizes', {}).keys()])

    easy_counts = []
    medium_counts = []
    hard_counts = []

    for step in steps:
        step_str = str(step)
        bucket_data = history['bucket_sizes'][step_str]
        easy_counts.append(bucket_data.get('easy', 0))
        medium_counts.append(bucket_data.get('medium', 0))
        hard_counts.append(bucket_data.get('hard', 0))

    # Convert to percentages
    total_tasks = np.array(easy_counts) + np.array(medium_counts) + np.array(hard_counts)
    easy_pct = 100 * np.array(easy_counts) / total_tasks
    medium_pct = 100 * np.array(medium_counts) / total_tasks
    hard_pct = 100 * np.array(hard_counts) / total_tasks

    # Create stacked area plot
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.fill_between(steps, 0, easy_pct,
                     alpha=0.7, color='#2ecc71', label='Easy')
    ax.fill_between(steps, easy_pct, easy_pct + medium_pct,
                     alpha=0.7, color='#f39c12', label='Medium')
    ax.fill_between(steps, easy_pct + medium_pct, 100,
                     alpha=0.7, color='#e74c3c', label='Hard')

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Percentage of Tasks (%)')
    ax.set_title('Curriculum Bucket Distribution Over Training')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / f'bucket_distribution.{format}',
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved bucket distribution plot to {output_path / f'bucket_distribution.{format}'}")


def plot_entropy_evolution(
    history: Dict,
    output_path: Path,
    format: str = 'png',
    max_tasks: int = 20
):
    """
    Plot entropy trajectories for individual tasks over training.

    Shows how model uncertainty changes for different tasks.
    Plots up to max_tasks randomly sampled tasks.
    """
    steps = sorted([int(s) for s in history.get('task_entropies', {}).keys()])

    # Get all task IDs
    first_step = str(steps[0])
    task_ids = list(history['task_entropies'][first_step].keys())

    # Sample tasks if there are too many
    if len(task_ids) > max_tasks:
        sampled_ids = np.random.choice(task_ids, size=max_tasks, replace=False)
    else:
        sampled_ids = task_ids

    # Extract entropy trajectories
    fig, ax = plt.subplots(figsize=(12, 6))

    for task_id in sampled_ids:
        entropies = []
        valid_steps = []

        for step in steps:
            step_str = str(step)
            if task_id in history['task_entropies'][step_str]:
                entropies.append(history['task_entropies'][step_str][task_id])
                valid_steps.append(step)

        if entropies:
            ax.plot(valid_steps, entropies, alpha=0.6, linewidth=1.5)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Semantic Entropy')
    ax.set_title(f'Entropy Evolution for {len(sampled_ids)} Sampled Tasks')
    ax.grid(True, alpha=0.3)

    # Add horizontal lines for bucket thresholds if available
    if 'thresholds' in history:
        ax.axhline(y=history['thresholds']['low'],
                   color='green', linestyle='--', alpha=0.5,
                   label=f'Easy threshold ({history["thresholds"]["low"]:.2f})')
        ax.axhline(y=history['thresholds']['high'],
                   color='red', linestyle='--', alpha=0.5,
                   label=f'Hard threshold ({history["thresholds"]["high"]:.2f})')
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_path / f'entropy_evolution.{format}',
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved entropy evolution plot to {output_path / f'entropy_evolution.{format}'}")


def plot_transition_matrix(
    history: Dict,
    output_path: Path,
    format: str = 'png'
):
    """
    Plot task transition matrix showing bucket changes.

    Shows how many tasks moved from each bucket to each other bucket
    between the first and last checkpoint.
    """
    steps = sorted([int(s) for s in history.get('task_buckets', {}).keys()])

    if len(steps) < 2:
        print("⚠ Need at least 2 checkpoints to compute transitions")
        return

    # Get initial and final bucket assignments
    initial_step = str(steps[0])
    final_step = str(steps[-1])

    initial_buckets = history['task_buckets'][initial_step]
    final_buckets = history['task_buckets'][final_step]

    # Build transition matrix
    buckets = ['easy', 'medium', 'hard']
    transition_counts = {b1: {b2: 0 for b2 in buckets} for b1 in buckets}

    for task_id in initial_buckets.keys():
        if task_id in final_buckets:
            from_bucket = initial_buckets[task_id]
            to_bucket = final_buckets[task_id]
            transition_counts[from_bucket][to_bucket] += 1

    # Convert to matrix for visualization
    matrix = np.zeros((3, 3))
    for i, b1 in enumerate(buckets):
        for j, b2 in enumerate(buckets):
            matrix[i, j] = transition_counts[b1][b2]

    # Normalize rows to percentages
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix_pct = 100 * matrix / (row_sums + 1e-10)

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(8, 7))

    sns.heatmap(matrix_pct, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=['Easy', 'Medium', 'Hard'],
                yticklabels=['Easy', 'Medium', 'Hard'],
                cbar_kws={'label': 'Percentage of Tasks (%)'},
                ax=ax)

    ax.set_xlabel('Final Bucket')
    ax.set_ylabel('Initial Bucket')
    ax.set_title(f'Task Transitions (Step {steps[0]} → {steps[-1]})')

    plt.tight_layout()
    plt.savefig(output_path / f'transition_matrix.{format}',
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved transition matrix to {output_path / f'transition_matrix.{format}'}")


def plot_learning_curves(
    history: Dict,
    output_path: Path,
    format: str = 'png'
):
    """
    Plot training metrics over time (loss, rewards, accuracy).

    Shows overall learning progress during training.
    """
    if 'metrics' not in history:
        print("⚠ No training metrics found in history")
        return

    metrics = history['metrics']

    # Create multi-panel plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Loss
    if 'loss' in metrics:
        steps = list(metrics['loss'].keys())
        values = list(metrics['loss'].values())
        axes[0, 0].plot(steps, values, linewidth=2, color='#3498db')
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Average Reward
    if 'avg_reward' in metrics:
        steps = list(metrics['avg_reward'].keys())
        values = list(metrics['avg_reward'].values())
        axes[0, 1].plot(steps, values, linewidth=2, color='#2ecc71')
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Average Reward')
        axes[0, 1].set_title('Average Reward')
        axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: KL Divergence
    if 'kl_loss' in metrics:
        steps = list(metrics['kl_loss'].keys())
        values = list(metrics['kl_loss'].values())
        axes[1, 0].plot(steps, values, linewidth=2, color='#e74c3c')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('KL Divergence')
        axes[1, 0].set_title('KL Divergence from Reference')
        axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Evaluation Accuracy (if available)
    if 'eval_accuracy' in metrics:
        steps = list(metrics['eval_accuracy'].keys())
        values = list(metrics['eval_accuracy'].values())
        axes[1, 1].plot(steps, values, linewidth=2, color='#9b59b6', marker='o')
        axes[1, 1].set_xlabel('Training Step')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].set_title('Evaluation Accuracy')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'No evaluation data',
                        ha='center', va='center', fontsize=12)
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path / f'learning_curves.{format}',
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved learning curves to {output_path / f'learning_curves.{format}'}")


def plot_sampling_weights(
    history: Dict,
    output_path: Path,
    format: str = 'png'
):
    """
    Plot how sampling weights for each bucket change over training.

    Shows the curriculum's dynamic adjustment of task selection probabilities.
    """
    if 'sampling_weights' not in history:
        print("⚠ No sampling weight data found in history")
        return

    steps = sorted([int(s) for s in history['sampling_weights'].keys()])

    easy_weights = []
    medium_weights = []
    hard_weights = []

    for step in steps:
        step_str = str(step)
        weights = history['sampling_weights'][step_str]
        easy_weights.append(weights.get('easy', 0))
        medium_weights.append(weights.get('medium', 0))
        hard_weights.append(weights.get('hard', 0))

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(steps, easy_weights, linewidth=2.5, color='#2ecc71',
            label='Easy', marker='o', markersize=4)
    ax.plot(steps, medium_weights, linewidth=2.5, color='#f39c12',
            label='Medium', marker='s', markersize=4)
    ax.plot(steps, hard_weights, linewidth=2.5, color='#e74c3c',
            label='Hard', marker='^', markersize=4)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Sampling Weight')
    ax.set_title('Curriculum Sampling Weights Over Training')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / f'sampling_weights.{format}',
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved sampling weights plot to {output_path / f'sampling_weights.{format}'}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate curriculum analysis visualizations'
    )
    parser.add_argument(
        '--history',
        type=str,
        required=True,
        help='Path to curriculum history JSON file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./figures',
        help='Output directory for plots (default: ./figures)'
    )
    parser.add_argument(
        '--format',
        type=str,
        choices=['png', 'pdf', 'svg'],
        default='png',
        help='Output format for plots (default: png)'
    )
    parser.add_argument(
        '--max_tasks',
        type=int,
        default=20,
        help='Maximum number of tasks to plot in entropy evolution (default: 20)'
    )
    parser.add_argument(
        '--plots',
        type=str,
        nargs='+',
        default=['all'],
        choices=['all', 'buckets', 'entropy', 'transitions', 'learning', 'weights'],
        help='Which plots to generate (default: all)'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load curriculum history
    print(f"\nLoading curriculum history from {args.history}...")
    history = load_curriculum_history(args.history)

    # Generate plots
    print(f"\nGenerating plots in {args.format} format...\n")

    plot_list = args.plots
    if 'all' in plot_list:
        plot_list = ['buckets', 'entropy', 'transitions', 'learning', 'weights']

    if 'buckets' in plot_list:
        plot_bucket_distribution(history, output_dir, args.format)

    if 'entropy' in plot_list:
        plot_entropy_evolution(history, output_dir, args.format, args.max_tasks)

    if 'transitions' in plot_list:
        plot_transition_matrix(history, output_dir, args.format)

    if 'learning' in plot_list:
        plot_learning_curves(history, output_dir, args.format)

    if 'weights' in plot_list:
        plot_sampling_weights(history, output_dir, args.format)

    print(f"\n✅ All plots saved to {output_dir}/")
    print(f"\nTo use these plots in your paper, reference them from LaTeX:")
    print(f"  \\includegraphics[width=0.8\\textwidth]{{{output_dir}/bucket_distribution.{args.format}}}")


if __name__ == '__main__':
    main()
