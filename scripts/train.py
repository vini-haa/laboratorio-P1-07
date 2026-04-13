"""
Fine-tuning script for Llama 2 7B using QLoRA (4-bit quantization + LoRA).
"""

import torch
from transformers import BitsAndBytesConfig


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
