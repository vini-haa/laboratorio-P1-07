"""
Script for generating synthetic instruction-response pairs
using the OpenAI API for fine-tuning a language model.

Domain: Python Programming
"""

import argparse
import json
import os
import random
import sys
import time

from openai import OpenAI


SYSTEM_PROMPT = """You are a Python programming instructor. Generate a JSON array of
instruction-response pairs about Python programming. Each pair must have:
- "prompt": a question or instruction about Python (beginner to advanced)
- "response": a clear, correct and educational answer

Cover diverse topics: data types, control flow, functions, classes, decorators,
generators, file I/O, error handling, list comprehensions, standard library, etc.

Return ONLY a valid JSON array, no markdown, no extra text. Example format:
[
  {"prompt": "What is a list comprehension in Python?", "response": "A list comprehension is..."},
  {"prompt": "How do you handle exceptions?", "response": "In Python, you use try/except blocks..."}
]"""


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


def generate_pairs(api_key: str, model: str, num_samples: int) -> list[dict]:
    """Generate instruction-response pairs using OpenAI API.

    Args:
        api_key: OpenAI API key.
        model: Model name to use for generation.
        num_samples: Total number of pairs to generate.

    Returns:
        List of dicts with 'prompt' and 'response' keys.
    """
    client = OpenAI(api_key=api_key)
    all_pairs: list[dict] = []
    batch_size = 10

    while len(all_pairs) < num_samples:
        remaining = num_samples - len(all_pairs)
        current_batch = min(batch_size, remaining)

        print(
            f"  Requesting batch of {current_batch} pairs ({len(all_pairs)}/{num_samples})..."
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Generate exactly {current_batch} Python instruction-response pairs.",
                },
            ],
            temperature=0.8,
        )

        raw_content = response.choices[0].message.content.strip()

        try:
            pairs = json.loads(raw_content)
        except json.JSONDecodeError:
            print("  Warning: failed to parse response, retrying...")
            time.sleep(1)
            continue

        if not isinstance(pairs, list):
            print("  Warning: response is not a list, retrying...")
            time.sleep(1)
            continue

        for pair in pairs:
            if "prompt" in pair and "response" in pair:
                all_pairs.append(
                    {"prompt": pair["prompt"], "response": pair["response"]}
                )

        time.sleep(0.5)

    return all_pairs[:num_samples]


def split_dataset(data: list[dict], ratio: float) -> tuple[list[dict], list[dict]]:
    """Split dataset into train and test sets with shuffling.

    Args:
        data: List of instruction-response pairs.
        ratio: Proportion of data for the training set.

    Returns:
        Tuple of (train_data, test_data).
    """
    shuffled = data.copy()
    random.shuffle(shuffled)

    split_index = int(len(shuffled) * ratio)
    return shuffled[:split_index], shuffled[split_index:]


def save_jsonl(data: list[dict], filepath: str) -> None:
    """Save a list of dicts to a JSONL file.

    Args:
        data: List of dicts to save.
        filepath: Path to the output file.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  Saved {len(data)} samples to {filepath}")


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
