#!/usr/bin/env python3
import sys
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_path = sys.argv[1] if len(sys.argv) > 1 else None
adapter_path = sys.argv[2] if len(sys.argv) > 2 else None
output_path = sys.argv[3] if len(sys.argv) > 3 else "./merged"

if not base_path or not adapter_path:
    print("Usage: python merge_model.py <base_model> <adapter> [output]")
    sys.exit(1)

print(f"{'='*60}")
print(f"[MERGE] LoRA adapter with base model")
print(f"{'='*60}")
print(f"Base model: {base_path}")
print(f"LoRA adapter: {adapter_path}")
print(f"Output: {output_path}")
print(f"{'='*60}\n")

if not os.path.exists(base_path):
    print(f"[ERROR] Base model not found: {base_path}")
    sys.exit(1)
if not os.path.exists(adapter_path):
    print(f"[ERROR] Adapter not found: {adapter_path}")
    sys.exit(1)

print("[1/4] Loading base model...", flush=True)
base = AutoModelForCausalLM.from_pretrained(base_path, trust_remote_code=True)
print(f"   ✅ Loaded", flush=True)

print("[2/4] Loading LoRA adapter...", flush=True)
model = PeftModel.from_pretrained(base, adapter_path)
print(f"   ✅ Loaded", flush=True)

print("[3/4] Merging weights (this may take a minute)...", flush=True)
merged = model.merge_and_unload()
print(f"   ✅ Merged", flush=True)

print(f"[4/4] Saving to {output_path}...", flush=True)
merged.save_pretrained(output_path)
AutoTokenizer.from_pretrained(adapter_path).save_pretrained(output_path)
print(f"   ✅ Saved", flush=True)

# Calculate size
total_size = 0
for root, dirs, files in os.walk(output_path):
    for f in files:
        total_size += os.path.getsize(os.path.join(root, f))

print(f"\n{'='*60}")
print(f"[DONE] Model merged successfully!")
print(f"{'='*60}")
print(f"Path: {output_path}")
print(f"Size: {total_size / (1024*1024):.1f} MB")
print(f"{'='*60}\n")
print(f"[HINT] Next step:")
print(f"   python convert_gguf.py {output_path} model-f16.gguf f16")