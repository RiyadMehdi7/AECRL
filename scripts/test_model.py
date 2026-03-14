#!/usr/bin/env python3
"""
Model Evaluation Script for AECRL

Load trained checkpoints and evaluate on benchmark datasets.
Computes pass@k and maj@k metrics.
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
import json
import sys
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.datasets import load_gsm8k_dataset, load_math_dataset
from src.data.preprocessing import format_dataset
from src.evaluation.metrics import extract_answer, normalize_answer
from src.utils import get_device


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained AECRL model")

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base model name (for LoRA)"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["gsm8k"],
        choices=["gsm8k", "math", "math500"],
        help="Datasets to evaluate on"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=8,
        help="Number of samples per problem (for pass@k)"
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Max evaluation samples (for quick testing)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for generation"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Max new tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results.json",
        help="Output JSON file"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "tpu", "xla"],
        help="Device to use (auto/cpu/cuda/tpu)"
    )

    return parser.parse_args()


def load_model_and_tokenizer(model_path: str, base_model: str, device: str):
    """Load model and tokenizer from checkpoint."""
    model_path = Path(model_path)

    print(f"\nLoading model from {model_path}")
    resolved_device, xm = get_device(device)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path if (model_path / "tokenizer_config.json").exists() else base_model
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Check if LoRA checkpoint
    is_lora = (model_path / "adapter_config.json").exists()

    if is_lora:
        print("Loading LoRA adapter...")
        from peft import PeftModel
        # Load base model first
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto" if (xm is None and resolved_device.type == "cuda") else None,
            trust_remote_code=True
        )
        # Load LoRA adapter
        model = PeftModel.from_pretrained(base, str(model_path))
        model = model.merge_and_unload()  # Merge for faster inference
    else:
        print("Loading full model...")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            device_map="auto" if (xm is None and resolved_device.type == "cuda") else None,
            trust_remote_code=True
        )

    model.eval()
    if xm is not None or resolved_device.type == "cpu":
        model = model.to(resolved_device)
    try:
        model_device = next(model.parameters()).device
        print(f"Model loaded on device: {model_device}")
    except StopIteration:
        print("Model loaded (device unknown)")

    return model, tokenizer


def generate_completions(
    model,
    tokenizer,
    prompts: List[str],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int = 1
) -> List[List[str]]:
    """Generate multiple completions for each prompt."""
    all_completions = []

    for prompt in tqdm(prompts, desc="Generating"):
        completions = []

        # Generate in batches
        for _ in range(0, num_samples, batch_size):
            current_batch_size = min(batch_size, num_samples - len(completions))

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=256
            ).to(next(model.parameters()).device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True if temperature > 0 else False,
                    num_return_sequences=current_batch_size,
                    pad_token_id=tokenizer.pad_token_id
                )

            # Decode
            batch_completions = tokenizer.batch_decode(outputs, skip_special_tokens=True)

            # Extract only the generated part (remove prompt)
            for completion in batch_completions:
                # Remove the prompt from completion
                if completion.startswith(prompt):
                    completion = completion[len(prompt):]
                completions.append(completion)

        all_completions.append(completions[:num_samples])

    return all_completions


def compute_pass_at_k(completions: List[List[str]], ground_truths: List[str], k: int) -> float:
    """
    Compute pass@k metric.

    pass@k = fraction of problems with at least one correct answer in top-k samples
    """
    correct = 0
    total = 0

    for comps, gt in zip(completions, ground_truths):
        # Extract and normalize answers
        predicted_answers = [extract_answer(c) for c in comps[:k]]
        gt_normalized = normalize_answer(gt)

        # Check if any prediction matches ground truth
        is_correct = any(
            normalize_answer(pred) == gt_normalized
            for pred in predicted_answers
        )

        if is_correct:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def compute_maj_at_k(completions: List[List[str]], ground_truths: List[str], k: int) -> float:
    """
    Compute maj@k (majority voting) metric.

    maj@k = fraction of problems where majority vote is correct
    """
    correct = 0
    total = 0

    for comps, gt in zip(completions, ground_truths):
        # Extract and normalize answers
        predicted_answers = [normalize_answer(extract_answer(c)) for c in comps[:k]]
        gt_normalized = normalize_answer(gt)

        # Majority vote
        if predicted_answers:
            vote_counts = Counter(predicted_answers)
            majority_answer = vote_counts.most_common(1)[0][0]

            if majority_answer == gt_normalized:
                correct += 1

        total += 1

    return correct / total if total > 0 else 0.0


def assess_dataset(
    model,
    tokenizer,
    dataset_name: str,
    split: str,
    num_samples: int,
    max_sample_count: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int
) -> Dict[str, Any]:
    """Evaluate model on a dataset."""
    print(f"\n{'='*60}")
    print(f"Evaluating on {dataset_name} ({split} split)")
    print(f"{'='*60}")

    # Load dataset
    if dataset_name == "gsm8k":
        dataset = load_gsm8k_dataset(split=split, max_samples=max_sample_count)
    elif dataset_name in ["math", "math500"]:
        dataset = load_math_dataset(split=split, max_samples=max_sample_count)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Format prompts
    model_name_lower = str(model.config.name_or_path).lower()
    if "qwen" in model_name_lower:
        model_type = "qwen"
    elif "llama" in model_name_lower:
        model_type = "llama"
    else:
        model_type = "generic"
    dataset = format_dataset(dataset, model_type=model_type)

    print(f"Dataset size: {len(dataset)}")

    # Extract prompts and ground truths
    prompts = [item['formatted_prompt'] for item in dataset]
    ground_truths = [item['answer'] for item in dataset]

    # Generate completions
    print(f"\nGenerating {num_samples} samples per problem...")
    completions = generate_completions(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        batch_size=batch_size
    )

    # Compute metrics
    print("\nComputing metrics...")
    results = {
        "dataset": dataset_name,
        "split": split,
        "num_problems": len(dataset),
        "num_samples": num_samples,
        "metrics": {}
    }

    # Compute pass@k for k in [1, num_samples]
    for k in [1, 4, 8, num_samples]:
        if k <= num_samples:
            pass_k = compute_pass_at_k(completions, ground_truths, k)
            results["metrics"][f"pass@{k}"] = pass_k
            print(f"  pass@{k}: {pass_k:.4f} ({pass_k*100:.2f}%)")

    # Compute maj@k
    for k in [4, 8, num_samples]:
        if k <= num_samples:
            maj_k = compute_maj_at_k(completions, ground_truths, k)
            results["metrics"][f"maj@{k}"] = maj_k
            print(f"  maj@{k}: {maj_k:.4f} ({maj_k*100:.2f}%)")

    # Store sample predictions for analysis
    results["sample_predictions"] = []
    for i in range(min(10, len(dataset))):  # First 10 examples
        results["sample_predictions"].append({
            "prompt": prompts[i][:200],  # Truncate for readability
            "ground_truth": ground_truths[i],
            "completions": completions[i],
            "extracted_answers": [extract_answer(c) for c in completions[i]]
        })

    return results


def main():
    """Main evaluation entry point."""
    args = parse_args()

    print("="*60)
    print("AECRL Model Evaluation")
    print("="*60)
    print(f"Model: {args.model_path}")
    print(f"Datasets: {args.datasets}")
    print(f"Num samples: {args.num_samples}")
    print(f"Output: {args.output}")
    print("="*60)

    # Load model
    model, tokenizer = load_model_and_tokenizer(
        args.model_path,
        args.base_model,
        args.device
    )

    # Evaluate on each dataset
    all_results = {
        "model_path": str(args.model_path),
        "base_model": args.base_model,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "datasets": {}
    }

    for dataset_name in args.datasets:
        results = assess_dataset(
            model=model,
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            split=args.split,
            num_samples=args.num_samples,
            max_sample_count=args.max_eval_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            batch_size=args.batch_size
        )
        all_results["datasets"][dataset_name] = results

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to {output_path}")
    print("="*60)

    # Print summary
    print("\nSummary:")
    for dataset_name, results in all_results["datasets"].items():
        print(f"\n{dataset_name}:")
        for metric, value in results["metrics"].items():
            print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")


if __name__ == "__main__":
    main()
