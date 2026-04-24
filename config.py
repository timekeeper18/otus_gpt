import torch

# ------------------- Модель -------------------
MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"
USE_4BIT = True                     # QLoRA: загружать в 4-битном формате

# ------------------- LoRA -------------------
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # для Qwen2

# ------------------- Обучение -------------------
OUTPUT_DIR = "./socratic_bot_lora"
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 3
LEARNING_RATE = 2e-4
FP16 = True                      # смешанная точность, если GPU поддерживает
LOGGING_STEPS = 10
SAVE_TOTAL_LIMIT = 3

# ------------------- Данные -------------------
DATASET_SIZE = 100               # для демонстрации создадим 100 примеров (можно больше)
# Файл с кастомным датасетом (если есть), если None — генерируем синтетику
CUSTOM_DATASET_PATH = None       # например "data/socratic_qa.json"

# ------------------- Вывод -------------------
DEVICE_MAP = "auto"              # автоматическое распределение
USE_GRADIO = True                # запускать ли веб-интерфейс после обучения