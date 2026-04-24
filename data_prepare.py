import json
import random
from datasets import Dataset
from config import DATASET_SIZE, CUSTOM_DATASET_PATH

def generate_socratic_data(num_samples=100):
    """
    Создаёт синтетический датасет "вопрос-ответ" в стиле Сократа.
    В реальном проекте вы загрузите свой JSONL/CSV.
    """
    questions = [
        "В чём смысл жизни?",
        "Что такое добродетель?",
        "Почему мы боимся смерти?",
        "Можно ли научить справедливости?",
        "Почему люди совершают зло?",
        "Что значит «познай самого себя»?",
        "Деньги делают человека счастливым?",
        "Всегда ли нужно слушаться законов?",
    ]
    answers = [
        "Смысл жизни — в стремлении к истине и добродетели. Непознанная жизнь не стоит того, чтобы её прожить.",
        "Добродетель — это знание того, как правильно поступать. Невежество — корень зла.",
        "Смерть — это или сон без сновидений, или переселение души. Чего же бояться?",
        "Научить справедливости можно через диалог. Но каждый должен сам прийти к истине.",
        "Зло — следствие незнания блага. Люди не желают себе зла намеренно.",
        "«Познай самого себя» значит: осознай границы своего невежества. Только тогда можно стать мудрым.",
        "Деньги — лишь средство. Но истинное счастье рождается из дружбы и размышлений.",
        "Законы нужно уважать, но если закон несправедлив, мудрый гражданин обязан его оспаривать.",
    ]
    dataset = []
    for i in range(num_samples):
        q = random.choice(questions)
        a = random.choice(answers)
        # можно добавить лёгкие вариации
        dataset.append({"question": q, "answer": a})
    return dataset

def load_or_create_dataset():
    if CUSTOM_DATASET_PATH:
        with open(CUSTOM_DATASET_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # ожидаем список словарей с ключами question/answer
    else:
        data = generate_socratic_data(DATASET_SIZE)

    # Преобразуем в HuggingFace Dataset и форматируем в промпт
    def format_for_model(example):
        text = f"Вопрос: {example['question']}\nОтвет Сократа: {example['answer']}"
        return {"text": text}

    hf_dataset = Dataset.from_list(data)
    hf_dataset = hf_dataset.map(format_for_model)
    return hf_dataset

if __name__ == "__main__":
    ds = load_or_create_dataset()
    print(f"Датасет создан, размер: {len(ds)}")
    print("Пример:", ds[0]["text"])