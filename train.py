# ============================================================
#  This version of the script is a revised public version, it differs from actual script to keep confidentiality but have everything to get going
#  The script was originally written to use google colab but later i decided to use RunPod because it is flexible in pricing

#  QLoRA Fine-Tuning, Mistral-7B-Instruct-v0.3
#  Author: Islam Kathat
# ============================================================

import os
import sys
import json
import torch
import argparse
import warnings
warnings.filterwarnings("ignore")

# ── Detect GPU and set optimal config ──────────────────────
def detect_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Enable GPU in Runtime > Change runtime type.")
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\n{'='*60}")
    print(f"  GPU  : {name}")
    print(f"  VRAM : {vram:.1f} GB")
    if "A100" in name or vram > 35:
        tier = "pro"
        print(f"  Tier : Colab Pro  → High-performance config")
    elif "V100" in name or vram > 14:
        tier = "pro_low"
        print(f"  Tier : Colab Pro (V100/low VRAM) → Balanced config")
    else:
        tier = "free"
        print(f"  Tier : Colab Free (T4) → Memory-efficient config")
    print(f"{'='*60}\n")
    return tier, vram

# ── GPU-adaptive hyperparameters ───────────────────────────
GPU_CONFIGS = {
    "free": {                          # T4 · 16 GB VRAM
        "lora_r": 16,
        "lora_alpha": 32,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,   # effective batch = 16
        "max_seq_length": 1024,
        "num_train_epochs": 2,
        "use_4bit": True,
        "compute_dtype": "float16",
        "bf16": False,
        "fp16": True,
        "optim": "paged_adamw_8bit",        # 8-bit optimizer saves ~2 GB
        "save_steps": 50,
    },
    "pro_low": {                       # V100 · 16 GB VRAM
        "lora_r": 32,
        "lora_alpha": 64,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,   # effective batch = 16
        "max_seq_length": 1536,
        "num_train_epochs": 3,
        "use_4bit": True,
        "compute_dtype": "float16",
        "bf16": False,
        "fp16": True,
        "optim": "paged_adamw_8bit",
        "save_steps": 50,
    },
    "pro": {                           # A100 · 40/80 GB VRAM
        "lora_r": 64,
        "lora_alpha": 128,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,   # effective batch = 16
        "max_seq_length": 2048,
        "num_train_epochs": 3,
        "use_4bit": True,
        "compute_dtype": "bfloat16",
        "bf16": True,
        "fp16": False,
        "optim": "paged_adamw_32bit",
        "save_steps": 25,
    },
}

# ── Prompt template (Mistral Instruct format) ───────────────
SYSTEM_PROMPT = (
    "You are an expert ML engineer specialising in large language model "
    "architecture and internals. Answer questions precisely and technically, "
    "assuming the reader has intermediate ML knowledge. Be accurate, cite "
    "relevant papers or models where appropriate, and never hallucinate facts."
)

def format_prompt(example: dict) -> str:
    """Convert an Alpaca example to Mistral Instruct chat format."""
    instruction = example["instruction"].strip()
    inp = example.get("input", "").strip()
    output = example["output"].strip()

    user_content = f"{instruction}\n\n{inp}" if inp else instruction

    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{user_content} [/INST] {output} </s>"
    )

# ── Dataset loader ──────────────────────────────────────────
def load_dataset_from_json(path: str):
    from datasets import Dataset
    with open(path) as f:
        data = json.load(f)
    # Validate
    required = {"instruction", "output"}
    for i, ex in enumerate(data):
        missing = required - set(ex.keys())
        if missing:
            raise ValueError(f"Example {i} missing keys: {missing}")
    formatted = [{"text": format_prompt(ex)} for ex in data]
    dataset = Dataset.from_list(formatted)
    print(f"  Loaded {len(dataset)} training examples")
    return dataset

# ── Model + tokenizer loader ────────────────────────────────
def load_model_and_tokenizer(cfg: dict):
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
    print(f"\n  Loading base model: {MODEL_ID}")

    compute_dtype = (
        torch.bfloat16 if cfg["compute_dtype"] == "bfloat16" else torch.float16
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["use_4bit"],
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,      # Extra 0.4 bits/param savings
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False           # Required for gradient checkpointing
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"        # Prevents warning with flash attention

    print(f"  Model loaded  ✓")
    print(f"  Tokenizer loaded  ✓")
    return model, tokenizer

# ── LoRA config ─────────────────────────────────────────────
def attach_lora(model, cfg: dict):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        # Target ALL linear layers — proven to outperform q/v only for instruction tuning
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"\n  LoRA attached  ✓")
    print(f"  Trainable params : {trainable:,}  ({100*trainable/total:.4f}%)")
    print(f"  LoRA rank        : {cfg['lora_r']}")
    print(f"  LoRA alpha       : {cfg['lora_alpha']}")
    return model

# ── Training ────────────────────────────────────────────────
def train(model, tokenizer, dataset, cfg: dict, output_dir: str):
    from trl import SFTTrainer, SFTConfig

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=cfg["optim"],
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        weight_decay=0.001,
        bf16=cfg["bf16"],
        fp16=cfg["fp16"],
        logging_steps=5,
        save_steps=cfg["save_steps"],
        save_total_limit=2,               # Keep only 2 checkpoints to save disk
        report_to="wandb",                # Change to "none" to disable W&B
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        packing=True,                     # Packs short examples together → faster
        group_by_length=True,             # Minimizes padding within each batch
    )

    eff_batch = (
        cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    )
    print(f"\n  Training config  ✓")
    print(f"  Effective batch  : {eff_batch}")
    print(f"  Max seq length   : {cfg['max_seq_length']}")
    print(f"  Epochs           : {cfg['num_train_epochs']}")
    print(f"  Optimizer        : {cfg['optim']}")

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
    )

    print("\n  Starting training...\n")
    trainer_stats = trainer.train()

    mins = trainer_stats.metrics["train_runtime"] / 60
    print(f"\n  Training complete  ✓  ({mins:.1f} minutes)")
    print(f"  Final loss: {trainer_stats.metrics['train_loss']:.4f}")

    trainer.save_model(output_dir)
    print(f"  Model saved to: {output_dir}")
    return trainer_stats

# ── Merge adapter into base model ───────────────────────────
def merge_and_save(output_dir: str, merged_dir: str):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
    print(f"\n  Merging LoRA adapter into base model...")

    # Load base in fp16 for merge (not quantized)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = PeftModel.from_pretrained(base, output_dir)
    model = model.merge_and_unload()          # Merge weights, discard adapter

    model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"  Merged model saved to: {merged_dir}  ✓")
    return merged_dir

# ── Push to HuggingFace Hub ─────────────────────────────────
def push_to_hub(merged_dir: str, hf_username: str, repo_name: str, hf_token: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi

    repo_id = f"{hf_username}/{repo_name}"
    print(f"\n  Pushing to HuggingFace Hub: {repo_id}")

    model = AutoModelForCausalLM.from_pretrained(
        merged_dir, torch_dtype=torch.float16, device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(merged_dir)

    model.push_to_hub(repo_id, token=hf_token, private=False)
    tokenizer.push_to_hub(repo_id, token=hf_token, private=False)

    api = HfApi()
    model_card = f"""---
language: en
license: apache-2.0
base_model: mistralai/Mistral-7B-Instruct-v0.3
tags:
  - fine-tuned
  - qlora
  - lora
  - llm-architecture
  - instruction-tuning
  - peft
---

# {repo_name}

Fine-tuned **Mistral-7B-Instruct-v0.3** on a custom instruction dataset covering
LLM architecture internals (attention mechanisms, transformers, training dynamics,
fine-tuning, scaling laws, inference optimisation, evaluation, and tokenisation).

## Training Details

| Parameter | Value |
|-----------|-------|
| Base model | mistralai/Mistral-7B-Instruct-v0.3 |
| Method | QLoRA (4-bit NF4 + LoRA) |
| Dataset | 500 custom instruction pairs |
| Domain | LLM architecture & internals |
| LoRA rank | 64 (Pro) / 16 (Free) |
| Trainable params | ~0.1% of base model |
| Optimizer | Paged AdamW |
| LR schedule | Cosine with 3% warmup |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("{repo_id}", torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")

prompt = "[INST] Explain how the KV cache works in transformer inference. [/INST]"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=300, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
"""
    api.upload_file(
        path_or_fileobj=model_card.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        token=hf_token,
    )
    print(f"  Pushed to Hub  ✓")
    print(f"  URL: https://huggingface.co/{repo_id}")

# ── Quick inference test ────────────────────────────────────
def run_inference_test(model, tokenizer, cfg: dict):
    print("\n" + "="*60)
    print("  INFERENCE TEST")
    print("="*60)

    test_questions = [
        "What is the difference between LoRA and QLoRA?",
        "Explain how the KV cache reduces inference cost.",
        "Why do modern LLMs use RMSNorm instead of LayerNorm?",
    ]

    model.eval()
    for q in test_questions:
        prompt = (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n{q} [/INST]"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("[/INST]")[-1].strip()
        print(f"\nQ: {q}")
        print(f"A: {response[:300]}...")
        print("-"*60)

# ── Main ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    default="llm_architecture_complete_dataset.json")
    parser.add_argument("--output_dir", default="./mistral-qlora-llm-arch")
    parser.add_argument("--merged_dir", default="./mistral-7b-llm-arch-merged")
    parser.add_argument("--hf_username",default="")
    parser.add_argument("--repo_name",  default="mistral-7b-llm-architecture-expert")
    parser.add_argument("--hf_token",   default="")
    parser.add_argument("--skip_merge", action="store_true")
    parser.add_argument("--skip_push",  action="store_true")
    parser.add_argument("--skip_test",  action="store_true")
    args = parser.parse_args()

    # 1. Detect GPU
    tier, vram = detect_gpu()
    cfg = GPU_CONFIGS[tier]

    # 2. Install check
    try:
        import transformers, peft, trl, bitsandbytes, datasets
    except ImportError:
        print("Run: pip install transformers peft trl bitsandbytes accelerate datasets wandb")
        sys.exit(1)

    # 3. Load dataset
    print("\n[Step 1/6] Loading dataset...")
    dataset = load_dataset_from_json(args.dataset)

    # 4. Load model
    print("\n[Step 2/6] Loading model + tokenizer...")
    model, tokenizer = load_model_and_tokenizer(cfg)

    # 5. Attach LoRA
    print("\n[Step 3/6] Attaching LoRA adapters...")
    model = attach_lora(model, cfg)

    # 6. Train
    print("\n[Step 4/6] Training...")
    train(model, tokenizer, dataset, cfg, args.output_dir)

    # 7. Inference test
    if not args.skip_test:
        print("\n[Step 5/6] Running inference test...")
        run_inference_test(model, tokenizer, cfg)

    # 8. Merge
    if not args.skip_merge:
        print("\n[Step 6a/6] Merging adapter into base model...")
        merge_and_save(args.output_dir, args.merged_dir)

    # 9. Push to Hub
    if not args.skip_push and args.hf_username and args.hf_token:
        print("\n[Step 6b/6] Pushing to HuggingFace Hub...")
        push_to_hub(
            args.merged_dir,
            args.hf_username,
            args.repo_name,
            args.hf_token,
        )
    elif not args.skip_push:
        print("\n  Skipping Hub push (no --hf_username / --hf_token provided)")

    print("\n" + "="*60)
    print("  ALL DONE  ✓")
    print("="*60)

if __name__ == "__main__":
    main()
