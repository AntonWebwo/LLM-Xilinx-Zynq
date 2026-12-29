# LLM на Xilinx Zynq: Запуск локального ИИ в контрольной плате Bitmain Antminer

> **Автор:** Антон Виноградов  
> **Дата:** Декабрь 2026  
> **Платформа:** Bitmain Antminer S9k/SE, S15, S17, S19, S19+ (Xilinx Zynq, ARM Cortex-A9)  
> **ОС:** OpenWrt 19.07.9 (SoftAlton)  
> **Репозиторий:** [GitHub - AntonWebwo](https://github.com/AntonWebwo)

---

## 📋 Оглавление

1. [Аннотация](#аннотация)
2. [Введение](#введение)
3. [Архитектура платформы](#архитектура-платформы)
4. [Кросс-компиляция llama.cpp](#кросс-компиляция-llamacpp)
5. [Подготовка моделей](#подготовка-моделей)
6. [Развёртывание на устройстве](#развёртывание-на-устройстве)
7. [Запуск сервера](#запуск-сервера)
8. [Работа с API](#работа-с-api)
9. [Дообучение моделей (SFT + LoRA)](#дообучение-моделей-sft--lora)
10. [Результаты тестирования](#результаты-тестирования)
11. [Заключение](#заключение)

---

## Аннотация

Данный документ описывает успешный эксперимент по запуску **крошечных языковых моделей** (Tiny LLM) на встроенных контрольных платах майнеров Bitmain Antminer серии S9–S19 на базе SoC Xilinx Zynq (ARM Cortex-A9, 2 ядра ~666 МГц, 220 МБ RAM).

Эксперимент доказал возможность локального инференса моделей размером до 135M параметров в квантовании Q8_0/Q4_K_M с приемлемой скоростью генерации (1.5–3.3 токена/сек) и качеством ответов, достаточным для задач мониторинга, диагностики и взаимодействия с оператором.

Представлен полный пайплайн: от кросс-компиляции `llama.cpp` под ARM до дообучения модели на специфичных данных Antminer и развёртывания HTTP-сервера с OpenAI-совместимым API.

---

## Введение

Контрольные платы Bitmain Antminer построены на базе SoC Xilinx Zynq, который содержит двухъядерный процессор ARM Cortex-A9 и FPGA-часть. Традиционно эти устройства используются исключительно для управления хеш-платами и связи с пулом.

**Цель эксперимента:** определить, возможно ли запустить локальную LLM непосредственно на контрольной плате для задач:
- Интерпретации логов и диагностики неисправностей
- Ответов на вопросы оператора через веб-интерфейс
- Автономной работы без зависимости от внешних API
- Интеграции в экосистему умного дома/промышленной автоматизации

**Результат:** ✅ Эксперимент успешен. Модели размером 100–135M параметров стабильно работают в оперативной памяти устройства.

---

## Архитектура платформы

| Параметр | Значение |
|----------|----------|
| **SoC** | Xilinx Zynq XC7Z010 / XC7Z020 |
| **CPU** | ARM Cortex-A9, 2 ядра, ~666 МГц |
| **RAM** | 256 МБ DDR3 (~220 МБ доступно ОС) |
| **Хранилище** | SD-карта (модели загружаются через mmap/mlock) |
| **ОС** | OpenWrt 19.07.9 (SoftAlton) |
| **Компилятор** | `arm-linux-gnueabihf-gcc/g++` |
| **Формат моделей** | GGUF (Q8_0, Q4_K_M, F16) |

> ⚠️ **Физический предел:** модели >200M параметров не помещаются в RAM без swap, что критически снижает производительность.

---

## Кросс-компиляция llama.cpp

### 1. Подготовка toolchain-файла

Создайте файл `arm-zynq.toolchain.cmake` в корне репозитория `llama.cpp`:

```cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc)
set(CMAKE_CXX_COMPILER arm-linux-gnueabihf-g++)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_C_FLAGS "-march=armv7-a -mfpu=neon -mfloat-abi=hard" CACHE STRING "")
set(CMAKE_CXX_FLAGS "-march=armv7-a -mfpu=neon -mfloat-abi=hard" CACHE STRING "")
```

### 2. Сборка бинарников

```bash
cd /path/to/llama.cpp
rm -rf build-arm
mkdir -p build-arm && cd build-arm

cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../arm-zynq.toolchain.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_BACKEND_DL=OFF \
    -DGGML_BUILD_SHARED=OFF \
    -DGGML_CCACHE=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DGGML_RPC=ON

cmake --build . --target llama-server ggml-rpc-server llama-cli llama-quantize -j$(nproc)
```

### 3. Проверка и копирование

```bash
file bin/llama-server bin/llama-cli bin/llama-quantize
ls -lh bin/llama-server bin/llama-cli bin/llama-quantize

scp bin/llama-server bin/llama-cli bin/llama-quantize root@10.1.163.214:/usr/local/bin/
```

> **Примечание:** В каталоге `/bin` данного репозитория уже находятся два статически слинкованных бинарных файла: `llama-server` и `llama-cli`. Вы можете сразу испытать их на своих контрольных платах без необходимости самостоятельной компиляции.

---

## Подготовка моделей

### Рекомендуемые модели

| Модель | Параметры | Размер (Q8_0) | Русский | Качество |
|--------|-----------|---------------|---------|----------|
| **SmolLM2-135M-Instruct** | 135M | ~138 МБ | ❌ | ✅ Отлично |
| **Nano-1.3-Lite** | 110M | ~120 МБ | ✅ | ⚠️ Base only |
| **RusMind-Zernyshko-1** | ~100M | ~71 МБ (F16) | ✅ | ✅ Хорошо |
| **Zephyr-SmolLLaMA-100M** | 100M | ~109 МБ | ❌ | ❌ Нестабильно |

### Скачивание и конвертация

Для скачивания модели используйте следующий скрипт `download_model.py`:

```python
#!/usr/bin/env python3
from huggingface_hub import snapshot_download
import sys

repo_id = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct"
local_dir = sys.argv[2] if len(sys.argv) > 2 else "./SmolLM2-135M-Instruct"

print(f"Downloading {repo_id} -> {local_dir}")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False
)
print("Done.")
```

Запуск:
```bash
python download_model.py HuggingFaceTB/SmolLM2-135M-Instruct ./SmolLM2-135M-Instruct
```

### Конвертация в GGUF и квантование

Для конвертации используйте скрипт `convert_gguf.py`:

```python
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
    subprocess.run(cmd, check=True, capture_output=True, text=True)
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
```

Запуск конвертации:
```bash
python convert_gguf.py ./SmolLM2-135M-Instruct model-f16.gguf f16
```

Для квантования используйте скрипт `quantize.py`:

```python
#!/usr/bin/env python3
import subprocess
import sys
import os

input_file = sys.argv[1] if len(sys.argv) > 1 else None
output_file = sys.argv[2] if len(sys.argv) > 2 else "model-q8_0.gguf"
quant_type = sys.argv[3] if len(sys.argv) > 3 else "Q8_0"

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
```

Запуск квантования:
```bash
python quantize.py model-f16.gguf model-q8_0.gguf Q8_0
```

### Копирование на SD-карту

```bash
scp model-q8_0.gguf root@10.1.163.214:/mnt/sdcard/smollm2-135m-q8_0.gguf
```

---

## Развёртывание на устройстве

### Монтирование SD-карты

Убедитесь, что SD-карта смонтирована:

```bash
mount | grep sdcard
# Если не смонтирована:
mount /dev/mmcblk0p1 /mnt/sdcard
```

### Проверка бинарников

Если вы используете готовые бинарники из `/bin`:

```bash
chmod +x /usr/local/bin/llama-server
/usr/local/bin/llama-server --version
```

---

## Запуск сервера

### Оптимальная конфигурация

```bash
/root/llama-server \
    -m /mnt/sdcard/smollm2-135m-q8_0.gguf \
    --load-mode mmap \
    -t 2 \
    -c 512 \
    -b 16 \
    -ub 8 \
    -np 1 \
    --prio 2 \
    --no-cache-prompt \
    --no-ui \
    --no-context-shift \
    --flash-attn off \
    --host 0.0.0.0 \
    --port 8080
```

### Описание ключевых параметров

| Параметр | Значение | Описание |
|----------|----------|----------|
| `-m` | путь к .gguf | Файл модели |
| `--load-mode` | `mmap` | Маппинг файла (экономит RAM) |
| `-t` | 2 | Количество потоков CPU |
| `-c` | 512 | Размер контекста (токены) |
| `-b` | 16 | Batch size для prompt processing |
| `-ub` | 8 | Micro-batch для генерации |
| `-np` | 1 | Количество параллельных слотов |
| `--prio` | 2 | Приоритет процесса (высокий) |
| `--no-cache-prompt` | — | Не кэшировать промпт |
| `--no-ui` | — | Отключить веб-интерфейс |
| `--host` | 0.0.0.0 | Слушать все интерфейсы |
| `--port` | 8080 | Порт HTTP API |

### Проверка работоспособности

```bash
curl -s http://10.1.163.214:8080/health
# Ответ: {"status": "ok"}
```

---

## Работа с API

### Базовый запрос (chat completions)

```bash
curl -s -X POST http://10.1.163.214:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "messages": [
            {"role": "user", "content": "Кто ты?"}
        ],
        "n_predict": 64,
        "temperature": 0.3,
        "top_k": 40,
        "top_p": 0.9,
        "repeat_penalty": 1.1
    }'
```

### Streaming-ответ с парсингом

```bash
curl -sN http://10.1.163.214:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Напиши простой пример PHP кода"}],"stream":true}' \
| grep '^data: ' \
| sed 's/^data: //' \
| while IFS= read -r line; do
    [ "$line" = "[DONE]" ] && break
    echo "$line" | python3 -c "
import sys, json
d = json.load(sys.stdin)
c = d['choices'][0]['delta'].get('content')
if c:
    print(c, end='', flush=True)
"
  done
echo
```

### Примеры использования

#### Мониторинг (стабильные ответы)
```json
{
  "messages": [{"role": "user", "content": "Температура платы 1?"}],
  "n_predict": 64,
  "temperature": 0.2,
  "top_k": 20,
  "repeat_penalty": 1.1
}
```

#### Анализ логов
```json
{
  "messages": [{"role": "user", "content": "Проанализируй лог: temp=90C hash=0"}],
  "n_predict": 256,
  "temperature": 0.3,
  "repeat_penalty": 1.2
}
```

### Интеграция с Atomic Chat

1. Установите [Atomic Chat](https://github.com/atomic-chat/atomic-chat)
2. В настройках укажите endpoint: `http://10.1.163.214:8080/v1`
3. Модель будет определяться автоматически
4. Используйте чат-интерфейс для взаимодействия с ИИ на контрольной плате

---

## Дообучение моделей (SFT + LoRA)

### Зачем дообучать?

Базовые модели не знают специфики Antminer:
- Названия регистров FPGA
- Форматы логов bmminer
- Структуру хеш-плат
- Протоколы взаимодействия PIC16F1704

Дообучение позволяет модели «понимать» контекст устройства.

### Формат датасета (.jsonl)

```jsonl
{"messages": [{"role": "system", "content": "Ты — AI-ассистент в контрольной плате Bitmain Antminer."}, {"role": "user", "content": "Статус"}, {"role": "assistant", "content": "Майнер работает штатно. Температура 72°C, хешрейт 95 TH/s."}]}
{"messages": [{"role": "user", "content": "Температура хеш-платы 2?"}, {"role": "assistant", "content": "Хеш-плата 2: температура 70°C, хешрейт 31 TH/s, ошибок нет."}]}
{"messages": [{"role": "user", "content": "Что означает ошибка ASIC_FAIL?"}, {"role": "assistant", "content": "Ошибка ASIC_FAIL указывает на неисправность чипа на хеш-плате. Проверьте напряжение и температуру."}]}
```

**Рекомендации:**
- Минимум: 500 примеров
- Оптимально: 1000–2000 примеров
- 30–50% с `system`-ролью (самоидентификация)
- 20–30% многошаговых диалогов
- Короткие ответы (1–3 предложения)

### Скрипт обучения (train_sft.py)

```python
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
```

Запуск обучения:
```bash
python train_sft.py \
    --base ./SmolLM2-135M-Instruct \
    --data antminer_dataset.jsonl \
    --out antminer_lora_v2 \
    --epochs 10 \
    --lr 5e-5 \
    --max-length 512 \
    --lora-r 8 \
    --lora-alpha 16
```

### Критерии качества

| Loss | Accuracy | Статус |
|------|----------|--------|
| > 2.0 | < 50% | 🔴 Плохо |
| 1.0–2.0 | 50–70% | 🟠 Нормально |
| 0.5–1.0 | 70–85% | 🟡 Хорошо |
| < 0.5 | > 85% | ✅ Отлично |

### Слияние LoRA с базовой моделью

Скрипт `merge_model.py`:

```python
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
```

Запуск слияния:
```bash
python merge_model.py ./SmolLM2-135M-Instruct ./antminer_lora_v2/final ./merged
```

### Конвертация и квантование merged-модели

```bash
python convert_gguf.py ./merged model-f16.gguf f16
python quantize.py model-f16.gguf model-q8_0.gguf Q8_0
```

---

## Результаты тестирования

### Производительность на Xilinx Zynq

| Модель | Размер | Prompt (ток/с) | Gen (ток/с) | Качество | Стабильность |
|--------|--------|----------------|-------------|----------|--------------|
| **Zephyr-SmolLLaMA-100M Q8_0** | 109 МБ | 5.75–6.21 🥇 | 3.30–3.32 🥇 | ❌ Катастрофа | ✅ Стабильно |
| **Lazarus Q4_K_M** | 200 МБ | 4.25–4.44 | 2.44–2.46 | ❌ Катастрофа | ✅ Стабильно |
| **Nano-1.3-Lite Q8_0** | 120 МБ | 4.69–5.45 | 2.33–2.34 | ⚠️ Base only | ✅ Стабильно |
| **SmolLM2-135M Q4_K_M** | 105 МБ | 2.11–2.15 | 1.52–1.53 | ✅ Хорошо | ✅ Отлично |
| **RusMind-Zernyshko-1 F16** | 71 МБ | 2.04–2.17 | 1.48–1.49 | ✅ Хорошо | ✅ Отлично |
| **Qwen 0.5B Q4_K_M** | 397 МБ | 2.25 | 1.47 | ✅ Хорошо | ⚠️ Только swap |

### Награды

| Номинация | Победитель | Результат |
|-----------|------------|-----------|
| 🚀 Самая быстрая | Zephyr-SmolLLaMA-100M Q8_0 | 3.32 ток/с |
| 🧠 Самая умная | SmolLM2-135M Q4_K_M | Стабильные ответы |
| 🇷🇺 Лучший русский | RusMind-Zernyshko-1 F16 | Понимает вопросы |
| 💾 Самая маленькая | RusMind-Zernyshko-1 F16 | 71 МБ |
| ⚖️ Лучший баланс | Nano-1.3-Lite Q8_0 | 2.34 ток/с + русский |
| ❌ Самая бесполезная | Zephyr-100M Q8_0 | Быстрая, но бредит |

### Ключевые выводы

1. **Скорость ≠ Полезность.** Zephyr-100M в 2 раза быстрее SmolLM2, но полностью бесполезна из-за зацикливания.
2. **100M параметров — минимум** для осмысленной генерации. Модели <110M непригодны.
3. **Q8_0 даёт прирост ~50%** скорости по сравнению с Q4_K_M при минимальной потере качества.
4. **Оптимальный диапазон для Zynq:** 110–140M параметров в Q8_0.
5. **Русский язык** доступен только в Nano-1.3-Lite (completion) и RusMind-1 (instruct).

---

## Заключение

Эксперимент доказал жизнеспособность запуска локальных LLM на контрольных платах Bitmain Antminer. Несмотря на ограниченные ресурсы (220 МБ RAM, 666 МГц CPU), модели размером 100–135M параметров демонстрируют приемлемую производительность и качество ответов.

**Практическое применение:**
- ✅ Локальный ассистент для диагностики майнера
- ✅ Интерпретатор логов и ошибок
- ✅ Веб-интерфейс с естественным языком
- ✅ Автономная работа без внешних API
- ✅ База для экосистемы умного дома/ОПС

**Дальнейшие направления:**
- Оптимизация квантования (Q6_K, Q5_K_M)
- Интеграция с RAG для доступа к документации
- Fine-tuning под специфичные задачи (мониторинг температуры, анализ хешрейта)
- Создание модульной линейки устройств на базе переиспользуемых контрольных плат

---

> **Девиз:** *«Спаси электронику от свалки»*  
> **Контакт:** [Anton Vinogradov @ GitHub](https://github.com/AntonWebwo)

---

## Приложение A: Быстрая шпаргалка

```bash
# 1. Кросс-компиляция
cmake --build . --target llama-server llama-cli llama-quantize

# 2. Копирование на устройство
scp bin/* root@10.1.163.214:/usr/local/bin/

# 3. Запуск сервера
/root/llama-server -m /mnt/sdcard/model.gguf --load-mode mmap -t 2 -c 512 -b 16 --host 0.0.0.0 --port 8080 --no-ui

# 4. Проверка
curl -s http://10.1.163.214:8080/health

# 5. Запрос
curl -s -X POST http://10.1.163.214:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Привет"}]}'
```

## Приложение B: Полезные ссылки

- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [HuggingFace Hub](https://huggingface.co/)
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [Atomic Chat](https://github.com/atomic-chat/atomic-chat)

## Галерея

![Screenshot 1](/img/Screenshot_1.png)
![Screenshot 2](/img/Screenshot_2.png)
![Screenshot 3](/img/Screenshot_3.png)
