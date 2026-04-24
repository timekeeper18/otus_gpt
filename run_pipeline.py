# run_pipeline.py
import subprocess
import sys

def run_script(script_name):
    print(f"Запуск {script_name}...")
    result = subprocess.run([sys.executable, script_name])
    if result.returncode != 0:
        print(f"Ошибка в {script_name}")
        sys.exit(1)

if __name__ == "__main__":
    # Этап 1: подготовка данных (можно просто проверить)
    run_script("data_prepare.py")
    # Этап 2: обучение
    run_script("train.py")
    # Этап 3: запуск бота в Gradio
    run_script("inference.py", "--gradio")