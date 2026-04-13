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


def format_instruction(sample: dict) -> str:
    """Format a dataset sample into the instruction template for training.

    Args:
        sample: Dict with 'prompt' and 'response' keys.

    Returns:
        Formatted instruction string.
    """
    return f"""### Instruction:
{sample["prompt"]}

### Response:
{sample["response"]}
"""


def get_training_args(output_dir: str = "output_model") -> "TrainingArguments":
    """Create training arguments with optimized settings.

    Uses paged_adamw_32bit optimizer, cosine LR scheduler,
    and warmup ratio of 0.03 as required by the lab.

    Args:
        output_dir: Directory to save checkpoints.

    Returns:
        TrainingArguments instance.
    """
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        optim="paged_adamw_32bit",
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        save_steps=25,
        logging_steps=5,
        fp16=True,
        max_grad_norm=0.3,
        group_by_length=True,
        report_to="none",
    )


def train(dataset_path: str = "data/train.jsonl") -> None:
    """Run the full QLoRA fine-tuning pipeline.

    Args:
        dataset_path: Path to the training JSONL file.
    """
    from datasets import load_dataset
    from peft import get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    print("Loading dataset...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer()

    print("Preparing model for k-bit training...")
    model = prepare_model_for_kbit_training(model)

    print("Applying LoRA adapters...")
    lora_config = get_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Starting training...")
    training_args = get_training_args()

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=training_args,
        formatting_func=format_instruction,
        max_seq_length=512,
    )

    trainer.train()
    print("Training complete!")

    return trainer


if __name__ == "__main__":
    trainer = train()
    trainer.model.save_pretrained("output_model")
    print("Model adapter saved to output_model/")
