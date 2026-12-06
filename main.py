"""main.py — консольный чат с наставником (вариант из ДЗ 1, без браузера).

Основной вход в проект — веб-интерфейс: python server.py
Этот файл оставлен для быстрых проверок в терминале и для ноутбука.
"""

from agent import run_agent

if __name__ == "__main__":
    print("Code Mentor (консоль). Выход: Ctrl+C или пустая строка.")
    print("Код присылайте в тройных кавычках ``` ... ```\n")
    while True:
        try:
            text = input("Вы: ")
        except (EOFError, KeyboardInterrupt):
            print("\nПока!")
            break
        if not text.strip():
            break
        print("Наставник:", run_agent(text), "\n")
