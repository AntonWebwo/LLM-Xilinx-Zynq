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

### Скрипты автоматизации

Для упрощения процесса подготовки моделей в репозитории предоставлены готовые Python-скрипты в каталоге [`/templates`](/templates).

#### 1. Скачивание модели (`download_model.py`)
Скачивает модель с HuggingFace Hub.
```bash
python3 templates/download_model.py [repo_id] [local_dir]
# Пример: python3 templates/download_model.py HuggingFaceTB/SmolLM2-135M-Instruct ./my_model
```

#### 2. Конвертация в GGUF (`convert_gguf.py`)
Конвертирует модель из формата HF в GGUF (F16). Требует наличия репозитория `llama.cpp`.
```bash
python3 templates/convert_gguf.py <model_path> [output.gguf] [outtype]
# Пример: python3 templates/convert_gguf.py ./my_model model-f16.gguf f16
```

#### 3. Квантование (`quantize.py`)
Сжимает модель для экономии места и ускорения работы. Требует бинарник `llama-quantize`.
```bash
python3 templates/quantize.py <input.gguf> [output.gguf] [quant_type]
# Пример: python3 templates/quantize.py model-f16.gguf model-q8_0.gguf Q8_0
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

### Скрипты обучения и слияния

Все необходимые скрипты для обучения находятся в каталоге [`/templates`](/templates).

#### 1. Обучение (`train_sft.py`)
Запускает процесс Supervised Fine-Tuning с использованием LoRA.
```bash
python3 templates/train_sft.py \
    --base ./SmolLM2-135M-Instruct \
    --data antminer_dataset.jsonl \
    --out antminer_lora_v2 \
    --epochs 10 \
    --lr 5e-5 \
    --max-length 512 \
    --lora-r 8 \
    --lora-alpha 16
```

#### 2. Слияние адаптера (`merge_model.py`)
Объединяет базовую модель и обученный LoRA-адаптер в один файл.
```bash
python3 templates/merge_model.py ./SmolLM2-135M-Instruct ./antminer_lora_v2/final ./merged
```

#### 3. Конвертация и квантование
После слияния используйте скрипты `convert_gguf.py` и `quantize.py` (описаны выше) для подготовки финальной модели к запуску на Zynq.

### Критерии качества

| Loss | Accuracy | Статус |
|------|----------|--------|
| > 2.0 | < 50% | 🔴 Плохо |
| 1.0–2.0 | 50–70% | 🟠 Нормально |
| 0.5–1.0 | 70–85% | 🟡 Хорошо |
| < 0.5 | > 85% | ✅ Отлично |

### Пример переобученной модели
![Screenshot 1](/img/agent.jpg)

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

# 6. Быстрый запуск сервера с GUI
./llama-server -m /mnt/sdcard/smollm2-135m-instruct-q4_k_m.gguf -ngl 0 -t 2 -tb 2 -c 1024 --host 0.0.0.0 --port 8080 -lm mmap+mlock --ui-agent
```

## Пример работы GUI сервера в браузере

![Screenshot 1](/img/Screenshot_4.png)

## Приложение B: Полезные ссылки

- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [HuggingFace Hub](https://huggingface.co/)
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [Atomic Chat](https://github.com/atomic-chat/atomic-chat)

## Галерея

![Screenshot 1](/img/Screenshot_1.png)
![Screenshot 2](/img/Screenshot_2.png)
![Screenshot 3](/img/Screenshot_3.png)
