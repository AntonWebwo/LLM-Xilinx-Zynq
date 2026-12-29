#!/usr/bin/env python3
import subprocess
import sys
import os

model_path = sys.argv[1] if len(sys.argv) > 1 else None
output_file = sys.argv[2] if len(sys.argv) > 2 else "model-f16.gguf"
outtype = sys.argv[3] if len(sys.argv) > 3 else "f16"

if not model_path:
    print("Usage: python convert_gguf.py <model_path> [output.gguf] [f16|q8_0|q4_k_m]")
    sys.exit(1)

print(f"{'='*60}")
print(f"[CONVERT] HF → GGUF")
print(f"{'='*60}")
print(f"Source: {model_path}")
print(f"Output: {output_file}")
print(f"Type: {outtype}")
print(f"{'='*60}\n")

if not os.path.exists(model_path):
    print(f"[ERROR] Model not found: {model_path}")
    sys.exit(1)

convert_script = "llama.cpp/convert_hf_to_gguf.py"
if not os.path.exists(convert_script):
    print(f"[ERROR] Convert script not found: {convert_script}")
    print("[HINT] Clone llama.cpp repository")
    sys.exit(1)

cmd = [
    "python", convert_script,
    model_path,
    "--outfile", output_file,
    "--outtype", outtype
]

print(f"[1/2] Running conversion...")
print(f"   Command: {' '.join(cmd)}\n")

try:
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    
    if os.path.exists(output_file):
        size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print(f"\n{'='*60}")
        print(f"[DONE] Conversion completed!")
        print(f"{'='*60}")
        print(f"File: {output_file}")
        print(f"Size: {size_mb:.1f} MB")
        print(f"Type: {outtype.upper()}")
        print(f"{'='*60}\n")
    else:
        print(f"[ERROR] Output file not created: {output_file}")
        sys.exit(1)
except subprocess.CalledProcessError as e:
    print(f"\n[ERROR] Conversion failed!")
    print(f"Error code: {e.returncode}")
    print(f"Output: {e.stderr}")
    sys.exit(1)