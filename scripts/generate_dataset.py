"""
Script for generating synthetic instruction-response pairs
using the OpenAI API for fine-tuning a language model.

Domain: Python Programming
"""

import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic dataset for LLM fine-tuning"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=55,
        help="Number of instruction-response pairs to generate (default: 55)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Directory to save the generated dataset (default: data)",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.9,
        help="Train/test split ratio (default: 0.9)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo",
        help="OpenAI model to use for generation (default: gpt-3.5-turbo)",
    )
    return parser.parse_args()


def generate_pairs(api_key, model, num_samples):
    """Generate instruction-response pairs using OpenAI API."""
    # TODO: implement API call logic
    raise NotImplementedError("API integration not yet implemented")


def split_dataset(data, ratio):
    """Split dataset into train and test sets."""
    # TODO: implement train/test split
    raise NotImplementedError("Split logic not yet implemented")


def save_jsonl(data, filepath):
    """Save a list of dicts to a JSONL file."""
    # TODO: implement JSONL saving
    raise NotImplementedError("JSONL export not yet implemented")


def main():
    args = parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Generating {args.num_samples} samples using {args.model}...")
    data = generate_pairs(api_key, args.model, args.num_samples)

    print(
        f"Splitting dataset ({args.split_ratio:.0%} train / {1 - args.split_ratio:.0%} test)..."
    )
    train_data, test_data = split_dataset(data, args.split_ratio)

    train_path = os.path.join(args.output_dir, "train.jsonl")
    test_path = os.path.join(args.output_dir, "test.jsonl")

    save_jsonl(train_data, train_path)
    save_jsonl(test_data, test_path)

    print(f"Done! Saved {len(train_data)} train and {len(test_data)} test samples.")


if __name__ == "__main__":
    main()
