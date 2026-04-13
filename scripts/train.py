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
