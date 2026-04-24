import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from huggingface_hub import snapshot_download

from config import MODEL_NAME, OUTPUT_DIR

# ------------------------------------------------------------
# 1. Функция для принудительной загрузки модели (если отсутствует)
# ------------------------------------------------------------
def ensure_model_downloaded(model_id: str, local_dir: str = None):
    """
    Проверяет, загружена ли модель в кэш или в local_dir.
    Если нет — скачивает через snapshot_download с прогресс-баром.
    """
    # Определим путь, где Hugging Face хранит кэш
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_folder = model_id.replace("/", "--")
    possible_path = os.path.join(cache_dir, f"models--{model_folder}")

    # Если пользователь указал local_dir, проверяем его
    if local_dir and os.path.exists(local_dir):
        print(f"✅ Модель уже найдена в {local_dir}")
        return local_dir
    # Иначе проверяем стандартный кэш
    elif os.path.exists(possible_path):
        print(f"✅ Модель уже загружена в кэш: {possible_path}")
        return None  # None означает, что from_pretrained возьмёт из кэша
    else:
        print(f"⬇️ Модель {model_id} не найдена локально. Начинаем загрузку...")
        # Скачиваем в текущую директорию (можно изменить)
        download_path = local_dir if local_dir else f"./{model_id.replace('/', '_')}"
        snapshot_download(
            repo_id=model_id,
            local_dir=download_path,
            local_dir_use_symlinks=False,
            resume_download=True,
            ignore_patterns=["*.h5", "*.ot", "*.msgpack"]  # игнорируем ненужные форматы
        )
        print(f"✅ Модель загружена в {download_path}")
        return download_path

# ------------------------------------------------------------
# 2. Загрузка донастроенной модели (база + LoRA)
# ------------------------------------------------------------
def load_finetuned_model():
    # Шаг A: гарантируем, что базовая модель скачана
    local_model_path = ensure_model_downloaded(MODEL_NAME, local_dir=None)

    # Шаг B: загружаем базовую модель (из кэша или из скачанной папки)
    if local_model_path:
        base_model = AutoModelForCausalLM.from_pretrained(
            local_model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Шаг C: загружаем обученные LoRA-адаптеры (если есть)
    if os.path.exists(OUTPUT_DIR):
        print(f"🔁 Загружаем LoRA-адаптеры из {OUTPUT_DIR}")
        model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    else:
        print("⚠️ Адаптеры не найдены. Используется только базовая модель (без донастройки).")
        model = base_model

    model.eval()
    return model, tokenizer

# ------------------------------------------------------------
# 3. Генерация ответа
# ------------------------------------------------------------
def generate_response(model, tokenizer, user_input, max_new_tokens=256, temperature=0.7):
    prompt = f"Вопрос: {user_input}\nОтвет Сократа:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("Ответ Сократа:")[-1].strip()
    return answer

# ------------------------------------------------------------
# 4. Режимы запуска (консоль / Gradio)
# ------------------------------------------------------------
def chat_interactive():
    print("Загрузка модели (при первом запуске может скачиваться до 1 ГБ)...")
    model, tokenizer = load_finetuned_model()
    print("Бот-Сократ готов. Введите 'exit' для выхода.")
    while True:
        user = input("\nВы: ")
        if user.lower() == "exit":
            break
        reply = generate_response(model, tokenizer, user)
        print(f"Сократ: {reply}")

def run_gradio():
    import gradio as gr
    model, tokenizer = load_finetuned_model()

    def respond(message, history):
        return generate_response(model, tokenizer, message)

    gr.ChatInterface(
        fn=respond,
        title="Бот-Сократ",
        description="Задайте вопрос в духе древнегреческой философии.",
    ).launch(share=False)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--gradio":
        run_gradio()
    else:
        chat_interactive()