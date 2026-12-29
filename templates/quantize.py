#!/usr/bin/env python3
import subprocess
import sys
import os

input_file = sys.argv[1] if len(sys.argv) > 1 else None
output_file = sys.argv[2] if len(sys.argv) > 2 else "model-q4.gguf"
quant_type = sys.argv[3] if len(sys.argv) > 3 else "Q4_K_M"

if not input_file:
    print("Usage: python quantize.py <input.gguf> [output.gguf] [Q4_K_M|Q8_0|Q2_K|...]")
    sys.exit(1)

QUANT_INFO = {
    "Q2_K": "2-bit, maximum compression (for embedded)",
    "Q3_K_S": "3-bit, small",
    "Q3_K_M": "3-bit, medium",
    "Q3_K_L": "3-bit, large",
    "Q4_K_S": "4-bit, small",
    "Q4_K_M": "4-bit, medium (balanced)",
    "Q5_K_S": "5-bit, small",
    "Q5_K_M": "5-bit, medium (good quality)",
    "Q6_K": "6-bit, high quality",
    "Q8_0": "8-bit, near lossless",
    "F16": "16-bit, no compression",
}

print(f"{'='*60}")
print(f"[QUANTIZE] GGUF compression")
print(f"{'='*60}")
print(f"Input: {input_file}")
print(f"Output: {output_file}")
print(f"Type: {quant_type}")
print(f"Info: {QUANT_INFO.get(quant_type, 'unknown')}")
print(f"{'='*60}\n")

if not os.path.exists(input_file):
    print(f"[ERROR] File not found: {input_file}")
    sys.exit(1)

quantize_bin = "./llama/llama-quantize"
if not os.path.exists(quantize_bin):
    # Try alternative paths
    for path in ["./llama.cpp/build/bin/llama-quantize", "./llama-quantize", "/usr/local/bin/llama-quantize"]:
        if os.path.exists(path):
            quantize_bin = path
            break
    
    if not os.path.exists(quantize_bin):
        print(f"[ERROR] Quantize binary not found")
        print("[HINT] Build llama.cpp or download binary")
        sys.exit(1)

input_size = os.path.getsize(input_file)
print(f"[1/3] Input size: {input_size / (1024*1024):.1f} MB")

cmd = [quantize_bin, input_file, output_file, quant_type]
print(f"[2/3] Running quantization...")
print(f"   Command: {' '.join(cmd)}\n")

try:
    subprocess.run(cmd, check=True)
except subprocess.CalledProcessError as e:
    print(f"\n[ERROR] Quantization failed!")
    print(f"Error code: {e.returncode}")
    sys.exit(1)

if not os.path.exists(output_file):
    print(f"[ERROR] Output file not created: {output_file}")
    sys.exit(1)

output_size = os.path.getsize(output_file)
compression = (1 - output_size / input_size) * 100

print(f"[3/3] Quantization completed")
print(f"\n{'='*60}")
print(f"[DONE] Model compressed!")
print(f"{'='*60}")
print(f"Input:  {input_size / (1024*1024):.1f} MB")
print(f"Output: {output_size / (1024*1024):.1f} MB")
print(f"Compression: {compression:.1f}%")
print(f"Type: {quant_type}")
print(f"{'='*60}\n")