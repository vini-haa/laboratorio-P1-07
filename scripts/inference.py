"""
Inference script to test the fine-tuned LoRA adapter on Llama 2 7B.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "meta-llama/Llama-2-7b-hf"
ADAPTER_PATH = "output_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned model")
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Instruction prompt to send to the model",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=ADAPTER_PATH,
        help=f"Path to the LoRA adapter (default: {ADAPTER_PATH})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate (default: 256)",
    )
    return parser.parse_args()


def load_model_with_adapter(
    adapter_path: str,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load the base model with quantization and merge the LoRA adapter.

    Args:
        adapter_path: Path to the saved LoRA adapter.

    Returns:
        Tuple of (model_with_adapter, tokenizer).
    """
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(model, adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
) -> str:
    """Generate a response from the fine-tuned model.

    Args:
        model: The model with LoRA adapter loaded.
        tokenizer: The tokenizer.
        prompt: User instruction.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Generated text response.
    """
    formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    response = full_output.split("### Response:\n")[-1].strip()
    return response


def main() -> None:
    args = parse_args()

    print("Loading model with LoRA adapter...")
    model, tokenizer = load_model_with_adapter(args.adapter_path)

    print(f"\nPrompt: {args.prompt}\n")
    response = generate_response(model, tokenizer, args.prompt, args.max_tokens)
    print(f"Response:\n{response}")


if __name__ == "__main__":
    main()
