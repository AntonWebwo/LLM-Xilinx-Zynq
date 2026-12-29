# Шаблоны Python-скриптов для работы с LLM

В этом каталоге находятся примеры скриптов на Python3, используемых в пайплайне подготовки, обучения и запуска языковых моделей (LLM) на контрольных платах Bitmain Antminer.

> **Примечание:** Перед использованием убедитесь, что у вас установлены необходимые зависимости (`transformers`, `peft`, `trl`, `huggingface_hub`, `datasets`) и рядом лежит клонированный репозиторий `llama.cpp` для использования встроенных утилит конвертации и квантования.

---

## 📜 Описание скриптов

### 1. `download_model.py`
**Назначение:** Скачивание модели с платформы HuggingFace Hub.  
**Зависимости:** `huggingface_hub`

**Аргументы:**
```bash
python3 download_model.py [repo_id] [local_dir]
```
- `repo_id` (опционально): ID репозитория на HF (по умолчанию: `BRR1154/SmolLM2-135M-Coder-v2`).
- `local_dir` (опционально): Локальная папка для сохранения (по умолчанию: `./SmolLM2-135M-Coder-v2`).

**Пример:**
```bash
python3 download_model.py HuggingFaceTB/SmolLM2-135M-Instruct ./my_model
```

---

### 2. `train_sft.py`
**Назначение:** Дообучение (Fine-tuning) модели методом SFT (Supervised Fine-Tuning) с использованием LoRA-адаптеров. Позволяет адаптировать модель под специфику Antminer (логи, регистры, команды).  
**Зависимости:** `transformers`, `peft`, `trl`, `datasets`, `torch`

**Аргументы:**
```bash
python3 train_sft.py --base <path> --data <file.jsonl> [опции]
```
- `--base`: Путь к базовой модели (обязательно).
- `--data`: Путь к датасету в формате JSONL (обязательно).
- `--out`: Папка для сохранения результатов (по умолчанию: `out`).
- `--epochs`: Количество эпох обучения (по умолчанию: 5).
- `--lr`: Скорость обучения (по умолчанию: 1e-4).
- `--max-length`: Максимальная длина контекста (по умолчанию: 512).
- `--lora-r`, `--lora-alpha`, `--lora-dropout`: Параметры LoRA.

**Пример:**
```bash
python3 train_sft.py --base ./SmolLM2-135M-Instruct --data antminer_dataset.jsonl --out lora_output --epochs 10 --lr 5e-5
```

---

### 3. `merge_model.py`
**Назначение:** Слияние базовой модели с обученным LoRA-адаптером в единую модель. Используется после этапа дообучения.  
**Зависимости:** `transformers`, `peft`

**Аргументы:**
```bash
python3 merge_model.py <base_model> <adapter> [output]
```
- `base_model`: Путь к оригинальной базовой модели.
- `adapter`: Путь к папке с сохраненным LoRA-адаптером.
- `output` (опционально): Папка для сохранения слитой модели (по умолчанию: `./merged`).

**Пример:**
```bash
python3 merge_model.py ./SmolLM2-135M-Instruct ./lora_output/final ./merged_model
```

---

### 4. `convert_gguf.py`
**Назначение:** Конвертация модели из формата HuggingFace (Safetensors/PyTorch) в формат GGUF (F16), необходимый для `llama.cpp`.  
**Зависимости:** Требует наличия скрипта `llama.cpp/convert_hf_to_gguf.py`.

**Аргументы:**
```bash
python3 convert_gguf.py <model_path> [output.gguf] [outtype]
```
- `model_path`: Путь к папке с исходной моделью HF.
- `output.gguf` (опционально): Имя выходного файла (по умолчанию: `model-f16.gguf`).
- `outtype` (опционально): Тип данных (по умолчанию: `f16`).

**Пример:**
```bash
python3 convert_gguf.py ./merged_model model-f16.gguf f16
```

---

### 5. `quantize.py`
**Назначение:** Квантование (сжатие) GGUF-модели для уменьшения размера и ускорения работы на слабых устройствах.  
**Зависимости:** Требует наличия бинарного файла `llama-quantize` (из сборки `llama.cpp`).

**Аргументы:**
```bash
python3 quantize.py <input.gguf> [output.gguf] [quant_type]
```
- `input.gguf`: Путь к исходному F16 файлу.
- `output.gguf` (опционально): Имя выходного файла (по умолчанию: `model-q4.gguf`).
- `quant_type` (опционально): Тип квантования (по умолчанию: `Q4_K_M`). Доступные: `Q8_0`, `Q4_K_M`, `Q5_K_M` и др.

**Пример:**
```bash
python3 quantize.py model-f16.gguf model-q8_0.gguf Q8_0
```

---

### 6. `agent.py`
**Назначение:** Простой AI-агент с поддержкой выполнения системных команд. Подключается к запущенному `llama-server` и может выполнять запросы пользователя, вызывая инструменты (например, `run_shell_command`).  
**Зависимости:** Стандартная библиотека Python (`json`, `subprocess`, `urllib`).

**Аргументы:**
```bash
python3 agent.py [--debug] [user_input]
```
- `--debug`: Включает подробный вывод отладочной информации.
- `user_input` (опционально): Текстовый запрос. Если не указан, скрипт переходит в интерактивный режим диалога.

**Пример (интерактивный режим):**
```bash
python3 agent.py
```

**Пример (одиночный запрос):**
```bash
python3 agent.py "Какая температура на плате?"
```

> **Важно:** Для работы `agent.py` необходимо, чтобы `llama-server` был запущен и доступен по адресу `http://127.0.0.1:8080`. Вы можете запустить сервер вручную или использовать возможности самого агента для управления процессами.
