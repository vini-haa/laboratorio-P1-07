"""
Fine-tuning script for Llama 2 7B using QLoRA (4-bit quantization + LoRA).
"""

import torch
from transformers import BitsAndBytesConfig

MODEL_NAME = "meta-llama/Llama-2-7b-hf"


def get_quantization_config() -> BitsAndBytesConfig:
    """Create 4-bit quantization config for QLoRA.

    Returns:
        BitsAndBytesConfig with nf4 quantization and float16 compute dtype.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def get_lora_config() -> "LoraConfig":
    """Create LoRA configuration for CAUSAL_LM fine-tuning.

    Hyperparameters as required by the lab:
        - Rank (r): 64
        - Alpha: 16
        - Dropout: 0.1

    Returns:
        LoraConfig for CAUSAL_LM task.
    """
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )


def load_model_and_tokenizer(
    model_name: str = MODEL_NAME,
) -> tuple["AutoModelForCausalLM", "AutoTokenizer"]:
    """Load the base model with 4-bit quantization and its tokenizer.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        Tuple of (model, tokenizer).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quantization_config = get_quantization_config()

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer
