#!/usr/bin/env python3
"""
train_sft.py — Universal SFT training script with clean single-line output.
Author: Anton Vinogradov https://github.com/AntonWebwo
"""
import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from peft import LoraConfig
from tqdm import tqdm

# ─── Отключаем мусорный вывод HuggingFace/TRL ───────────────────────────────
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("trl").setLevel(logging.ERROR)
logging.getLogger("datasets").setLevel(logging.ERROR)

# ─── Маппинг архитектур ─────────────────────────────────────────────────────
ARCHITECTURE_MODULES = {
    "LlamaForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "MistralForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "SmolLM2ForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "Qwen2ForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "QwenForCausalLM": ["c_attn", "c_proj"],
    "GPT2LMHeadModel": ["c_attn", "c_proj"],
    "GPTNeoForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "GPTNeoXForCausalLM": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "GPTJForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "PhiForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "Phi3ForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_up_proj", "down_proj"],
    "FalconForCausalLM": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "BloomForCausalLM": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "OPTForCausalLM": ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
    "GemmaForCausalLM": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "default": ["q_proj", "v_proj"],
}

def detect_architecture(model):
    config = model.config
    arch = config.architectures[0] if config.architectures else None
    if arch and arch in ARCHITECTURE_MODULES:
        return arch, ARCHITECTURE_MODULES[arch]
    model_name = config._name_or_path.lower()
    if "llama" in model_name or "smollm" in model_name or "mistral" in model_name:
        return "LlamaForCausalLM", ARCHITECTURE_MODULES["LlamaForCausalLM"]
    if "qwen" in model_name:
        return "Qwen2ForCausalLM", ARCHITECTURE_MODULES["Qwen2ForCausalLM"]
    if "gpt2" in model_name:
        return "GPT2LMHeadModel", ARCHITECTURE_MODULES["GPT2LMHeadModel"]
    if "phi" in model_name:
        return "PhiForCausalLM", ARCHITECTURE_MODULES["PhiForCausalLM"]
    if "gemma" in model_name:
        return "GemmaForCausalLM", ARCHITECTURE_MODULES["GemmaForCausalLM"]
    return "default", ARCHITECTURE_MODULES["default"]

def get_target_modules(model, custom=None):
    if custom: return custom
    arch, modules = detect_architecture(model)
    if modules is None: raise ValueError(f"Architecture {arch} does not support LoRA")
    available = set()
    for name, _ in model.named_modules():
        parts = name.split('.')
        if parts: available.add(parts[-1])
    valid = [m for m in modules if m in available]
    if not valid:
        print("⚠️  No matching modules, using default: q_proj, v_proj")
        return ["q_proj", "v_proj"]
    return valid

# ─── Чистый Callback ────────────────────────────────────────────────────────
class CleanTqdmCallback(TrainerCallback):
    def __init__(self, total_steps, log_file):
        self.total_steps = total_steps
        self.log_file = log_file
        self.pbar = None
        self.logs = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.pbar = tqdm(
            total=self.total_steps, desc="Training", unit="step",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}"
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self.pbar is None: return
        loss = logs.get('loss', 0)
        acc = logs.get('mean_token_accuracy', 0)
        lr = logs.get('learning_rate', 0)
        epoch = logs.get('epoch', 0)

        self.pbar.update(1)
        self.pbar.set_postfix_str(f"loss={loss:.3f} acc={acc*100:.0f}% lr={lr:.1e}")

        log_entry = {
            'step': state.global_step, 'epoch': round(epoch, 4),
            'loss': round(loss, 4), 'learning_rate': lr,
            'mean_token_accuracy': round(acc, 4),
            'timestamp': datetime.now().isoformat()
        }
        self.logs.append(log_entry)
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

    def on_epoch_end(self, args, state, control, **kwargs):
        ep = int(state.epoch)
        # Считаем средний loss за последние ~50 шагов (примерно эпоха)
        recent = self.logs[-(self.total_steps // max(args.num_train_epochs, 1)):]
        avg_loss = sum(l['loss'] for l in recent) / max(1, len(recent))
        # tqdm.write печатает НАД прогресс-баром, не ломая его
        tqdm.write(f"\n  ✅ Epoch {ep} | avg_loss={avg_loss:.3f} | step={state.global_step}")

    def on_train_end(self, args, state, control, **kwargs):
        if self.pbar: self.pbar.close()
        if self.logs:
            final = self.logs[-1]['loss']
            summary = {
                'total_steps': state.global_step, 'final_loss': final,
                'start_time': self.logs[0]['timestamp'],
                'end_time': datetime.now().isoformat()
            }
            with open(self.log_file.replace('.jsonl', '_summary.json'), 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"\n✅ Done! Final loss: {final:.3f}")
            print(f"📊 Logs: {self.log_file}")

# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Universal SFT training script")
    parser.add_argument("--base", required=True, help="Path to base model")
    parser.add_argument("--out", default="out", help="Output directory")
    parser.add_argument("--data", required=True, help="Dataset file (JSONL)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", nargs='+', help="Custom target modules")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dataset-format", choices=["messages", "instruction", "completion"], default="messages")
    parser.add_argument("--assistant-only-loss", action="store_true", default=True)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "training_log.jsonl"

    print(f"{'='*70}\n[START] Universal SFT Training\n{'='*70}")
    print(f"Base: {args.base} | Data: {args.data} | Out: {out_dir}")
    print(f"Epochs: {args.epochs}, LR: {args.lr}, LoRA: r={args.lora_r}\n")

    # 1. Tokenizer
    print("[1/6] Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    try:
        with open("chat_template.jinja", "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()
        print("   ✅ chat_template.jinja loaded")
    except FileNotFoundError:
        print("   ℹ️  Using default chat template")

    # 2. Model
    print("[2/6] Loading model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, trust_remote_code=True)
    if model.config.pad_token_id is None: model.config.pad_token_id = tokenizer.pad_token_id
    arch, target_modules = detect_architecture(model)
    if args.target_modules: target_modules = args.target_modules
    print(f"   Arch: {arch} | Modules: {target_modules}")

    # 3. Dataset
    print("[3/6] Loading dataset...", flush=True)
    ds = load_dataset("json", data_files=args.data, split="train")
    print(f"   Loaded {len(ds)} examples | Cols: {ds.column_names}")

    # 4. LoRA
    print("[4/6] Configuring LoRA...", flush=True)
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=target_modules, task_type="CAUSAL_LM", bias="none",
    )

    # 5. Training config
    print("[5/6] Configuring training...", flush=True)
    total_steps = (len(ds) * args.epochs) // (args.batch_size * args.grad_accum)
    training_args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=False, use_cpu=True,
        logging_steps=1,               # Считаем метрики каждый шаг
        save_strategy="epoch",
        save_total_limit=3,
        report_to="none",
        optim="adamw_torch",
        max_length=args.max_length,
        disable_tqdm=True,             # Отключаем встроенный tqdm HF
        assistant_only_loss=args.assistant_only_loss,
    )

    # 6. Train
    print("[6/6] Starting training...\n", flush=True)
    trainer = SFTTrainer(
        model=model, args=training_args, train_dataset=ds,
        peft_config=lora_config, processing_class=tokenizer,
        callbacks=[CleanTqdmCallback(total_steps, str(log_file))],
    )
    trainer.train()

    print(f"\n{'='*70}\n[SAVE] Saving to {out_dir}/final\n{'='*70}", flush=True)
    trainer.save_model(f"{out_dir}/final")
    tokenizer.save_pretrained(f"{out_dir}/final")
    print(f"[DONE] Training completed!\n{'='*70}")

if __name__ == "__main__":
    main()