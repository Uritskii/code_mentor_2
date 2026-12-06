"""build_tasks.py — пополняет tasks.json задачами из датасета CodeNet/BugNet.

Откуда берём задачи (источники из описания проекта):
- RunBugRun (ASSERT-KTH, https://github.com/giganticode/run_bug_run) —
  700 000+ пар «код с ошибкой / исправленный» из IBM CodeNet с тестами;
  распространяется как тяжёлая SQLite-база (~несколько ГБ).
- BugNet (alexjercan/bugnet на Hugging Face) — компактная производная
  того же CodeNet. Этот скрипт работает с ней: для учебного проекта
  гигабайтная база не нужна.

Почему не load_dataset(): у BugNet в репозитории лежит скрипт загрузки
(bugnet.py), а новые версии библиотеки datasets такие скрипты больше не
выполняют. Поэтому скачиваем сами файлы данных напрямую через
huggingface_hub — три небольших файла:
    Python_train.jsonl         — пары «код с ошибкой / исправленный»
    problem_descriptions.json  — условия задач (HTML)
    problem_tests.json         — примеры входа/выхода (тесты)

Что делает скрипт:
1. Скачивает три файла датасета (кэшируются, повторно не качает).
2. Оставляет задачи с коротким условием и компактными тестами.
3. ПРОВЕРЯЕТ каждую задачу запуском: эталонный код обязан пройти тесты,
   код с ошибкой — НЕ пройти (иначе брать её бессмысленно). Запуск
   идёт в отдельном процессе с таймаутом 3 секунды.
4. Дописывает задачи в tasks.json (существующие не трогает).
   Поле buggy_example никогда не отдаётся ни модели, ни интерфейсу —
   оно для преподавателя и будущих eval-сценариев.

Запуск (выполняете вы сами, локально):
    pip install huggingface_hub
    python build_tasks.py --count 10

Если Hugging Face недоступен из вашей сети, задайте зеркало перед запуском:
    # Windows (cmd):        set HF_ENDPOINT=https://hf-mirror.com
    # Windows (PowerShell): $env:HF_ENDPOINT="https://hf-mirror.com"
    # Linux/macOS:          export HF_ENDPOINT="https://hf-mirror.com"
"""

import argparse
import html
import json
import re
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent
TASKS_PATH = BASE_DIR / "tasks.json"
DATASET = "alexjercan/bugnet"
# Какие файлы датасета нам нужны (скачиваются напрямую, без скрипта загрузки)
DATA_FILES = ["Python_train.jsonl", "problem_descriptions.json", "problem_tests.json"]

MAX_TESTS_PER_TASK = 3      # сколько тестов хранить на задачу
MAX_STATEMENT_LEN = 2000    # длинные условия пропускаем — не поместятся в контекст
MAX_IO_LEN = 800            # слишком большие входы/выходы пропускаем
RUN_TIMEOUT = 3             # секунд на один запуск кода (как в tools.py)


def html_to_text(raw: str) -> str:
    """Условие в датасете лежит в HTML — переводим в чистый текст."""
    text = re.sub(r"<br\s*/?>", "\n", raw)
    text = re.sub(r"</(p|div|li|h\d|section|pre)>", "\n", raw)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    # Лёгкая чистка LaTeX-обрывков, которые встречаются в условиях AtCoder
    for src, dst in {"\\leq": "≤", "\\geq": "≥", "\\times": "×",
                     "\\neq": "≠", "\\ldots": "…", "\\cdot": "·"}.items():
        text = text.replace(src, dst)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    # Служебные строки AtCoder в начале условия убираем
    text = re.sub(r"^Score\s*:.*?\n+", "", text).strip()
    text = re.sub(r"^Problem Statement\s*\n+", "", text).strip()
    return text.strip()


def norm(output: str) -> str:
    """Нормализация вывода перед сравнением: хвостовые пробелы и пустые
    строки в конце у CodeNet гуляют, поэтому сравниваем без них."""
    return "\n".join(line.rstrip() for line in (output or "").strip().splitlines())


def run_code(code: str, stdin_text: str) -> tuple[str | None, int | str]:
    """Запускает код в отдельном процессе с таймаутом.
    Возвращает (stdout, код возврата) или (None, 'timeout')."""
    try:
        proc = subprocess.run(
            ["python3", "-c", code], input=stdin_text,
            capture_output=True, text=True, timeout=RUN_TIMEOUT,
        )
        return proc.stdout, proc.returncode
    except subprocess.TimeoutExpired:
        return None, "timeout"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Пополнить tasks.json задачами из CodeNet/BugNet")
    parser.add_argument("--count", type=int, default=10,
                        help="сколько задач добавить (по умолчанию 10)")
    args = parser.parse_args()

    # --- 1. Скачиваем файлы датасета (с зеркалом работает через HF_ENDPOINT)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("Нужен пакет: pip install huggingface_hub")

    paths = {}
    for name in DATA_FILES:
        try:
            paths[name] = hf_hub_download(DATASET, name, repo_type="dataset")
        except Exception as e:
            print(f"\nНе получилось скачать {name}: {type(e).__name__}: {e}")
            print("Если Hugging Face недоступен, задайте зеркало и повторите:")
            print("  set HF_ENDPOINT=https://hf-mirror.com   (Windows cmd)")
            print("  export HF_ENDPOINT=https://hf-mirror.com (Linux/macOS)")
            raise SystemExit(1)
        print(f"скачано: {name}")

    descriptions = {d["problem_id"]: d["description"]
                    for d in json.loads(Path(paths["problem_descriptions.json"])
                                        .read_text(encoding="utf-8"))}
    tests_by_pid: dict[str, list] = {}
    for t in json.loads(Path(paths["problem_tests.json"]).read_text(encoding="utf-8")):
        tests_by_pid.setdefault(t["problem_id"], []).append(
            {"input": t["input"], "expected": t["output"]})

    # --- 2. Отбираем задачи: короткое условие + тесты + эталон проходит
    print("\nПроверяю задачи запуском (эталон должен пройти тесты)…")
    good: dict[str, tuple[str, list, str]] = {}
    with open(paths["Python_train.jsonl"], encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid = row["problem_id"]
            if pid in good or pid not in descriptions or pid not in tests_by_pid:
                continue
            statement = html_to_text(descriptions[pid])
            if not (200 <= len(statement) <= MAX_STATEMENT_LEN):
                continue
            tests = [t for t in tests_by_pid[pid]
                     if len(t["input"]) <= MAX_IO_LEN
                     and len(t["expected"]) <= MAX_IO_LEN][:MAX_TESTS_PER_TASK]
            if not tests:
                continue
            # Эталонный код обязан пройти ВСЕ отобранные тесты
            if all((lambda out: out[0] is not None
                    and norm(out[0]) == norm(t["expected"]))
                   (run_code(row["pass"], t["input"])) for t in tests):
                good[pid] = (statement, tests, row["pass"])
            if len(good) >= args.count * 4:   # запас: не у всех найдётся «падающий» fail
                break
    print(f"  задач с рабочим эталоном: {len(good)}")

    # --- 3. Для каждой ищем код с ошибкой, который РЕАЛЬНО падает на тесте
    print("Ищу примеры ошибочных решений (должны падать на тестах)…")
    picked: dict[str, str] = {}
    with open(paths["Python_train.jsonl"], encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid = row["problem_id"]
            if pid not in good or pid in picked:
                continue
            first = good[pid][1][0]
            out, rc = run_code(row["fail"], first["input"])
            if out is None or rc != 0 or norm(out) != norm(first["expected"]):
                picked[pid] = row["fail"]
            if len(picked) >= args.count:
                break
    print(f"  с падающим примером ошибки: {len(picked)}")

    # --- 4. Дописываем в tasks.json
    existing = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    existing_ids = {t["id"] for t in existing}
    added = 0
    for pid, fail_code in picked.items():
        task_id = f"cn_{pid}"
        if task_id in existing_ids:
            continue
        statement, tests, _ = good[pid]
        existing.append({
            "id": task_id,
            "title": f"Задача из CodeNet ({pid})",
            "difficulty": "средняя",
            "source": "CodeNet",
            "statement": statement,
            "tests": tests,
            # Пример ошибки — только для преподавателя и eval'ов.
            # Модели и интерфейсу это поле не отдаётся
            # (см. tools.get_task и GET /tasks).
            "buggy_example": fail_code,
        })
        added += 1
        print(f"  + {task_id}: {len(tests)} тест(а)")

    TASKS_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"\nГотово: добавлено {added} задач, всего в каталоге {len(existing)}.")
    print("Перезапустите server.py, чтобы агент увидел новые задачи.")


if __name__ == "__main__":
    main()
