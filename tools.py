"""tools.py — инструменты агента: схема для модели, функция для кода,
проверки и обработка ошибок в harness (execute_tool).

Принципы из лекций 2–4:
- модель видит только имя, описание и схему аргументов — не тело функции;
- один pydantic-класс даёт и схему для модели, и валидацию для кода;
- ошибка возвращается как обычный результат {"error": ...}, а не исключением;
- эталонные ответы тестов модели НЕ возвращаются — чтобы утечка решения
  была невозможна архитектурно;
- всё, что касается одного диалога (присланный студентом код), живёт
  в состоянии сессии, а не в глобальных переменных процесса — иначе два
  одновременных диалога перепутают чужой код (лекции 3–4).
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

# Каталог задач и файл профиля студента лежат рядом со скриптом
BASE_DIR = Path(__file__).parent
TASKS = {t["id"]: t for t in json.loads((BASE_DIR / "tasks.json").read_text(encoding="utf-8"))}
PROFILE_PATH = BASE_DIR / "student_profile.json"
# Трассировка вызовов инструментов пишется в файл (JSON Lines: одна строка — один вызов),
# чтобы не засорять диалог в чате/ноутбуке
TRACE_PATH = BASE_DIR / "agent_trace.log"


def _log_tool_call(name: str, raw_args: dict) -> None:
    """Одна запись трассы: время, инструмент, аргументы."""
    entry = {"ts": datetime.now().isoformat(timespec="seconds"),
             "tool": name, "args": raw_args}
    with TRACE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def register_submitted_code(session: dict, code: str) -> None:
    """Вызывает harness: фиксирует код из сообщения студента.

    Реестр хранится В СОСТОЯНИИ СЕССИИ (state["submitted_code"]), а не
    в глобальной переменной: у сервиса много сессий, и код одного
    студента не должен быть доступен для запуска в чужом диалоге.
    """
    session.setdefault("submitted_code", []).append(code.strip())


class ToolError(Exception):
    """Ожидаемая ошибка инструмента — уйдёт модели как данные, а не как traceback."""


def _known_tasks_hint() -> str:
    """Короткая подсказка с id задач (каталог может быть большим после
    загрузки задач из датасета — показываем начало списка)."""
    ids = list(TASKS)
    shown = ", ".join(ids[:10])
    return f"Доступные id: {shown}" + (f" … (всего {len(ids)})" if len(ids) > 10 else "")


# ---------------------------------------------------------------- схемы аргументов

class GetTaskArgs(BaseModel):
    # id задачи — строка, а не Literal: каталог пополняется из tasks.json,
    # и пересобирать схему при каждом добавлении задачи не нужно.
    # Корректность id проверяет код (get_task), а не схема.
    task_id: str = Field(description="Идентификатор задачи из каталога")


class RunTestsArgs(BaseModel):
    task_id: str = Field(description="Идентификатор задачи, к которой относится код")
    code: str = Field(
        description="Полный текст решения студента на Python. "
                    "Программа читает входные данные из stdin и печатает ответ.",
        max_length=10_000,
    )


class RecordMistakeArgs(BaseModel):
    task_id: str = Field(description="Задача, в которой ошибся студент")
    category: Literal[
        "input_parsing",   # неверно прочитал входные данные
        "boundary",        # граничные случаи: ноль, пустой ввод, отрицательные
        "off_by_one",      # ошибка на единицу в циклах/индексах
        "logic",           # неверная логика решения
        "output_format",   # формат вывода не совпадает с требуемым
    ] = Field(description="Категория ошибки — строго из списка")
    note: str = Field(description="Одно предложение: в чём именно ошибка", max_length=300)


# ---------------------------------------------------------------- реализация

def get_task(args: GetTaskArgs) -> dict:
    """Возвращает условие задачи. Тесты намеренно не отдаются —
    модель не должна видеть эталонные ответы."""
    task = TASKS.get(args.task_id)
    if task is None:
        raise ToolError(f"Задача '{args.task_id}' не найдена. {_known_tasks_hint()}")
    return {"task_id": task["id"], "title": task["title"], "statement": task["statement"]}


def run_tests(args: RunTestsArgs, session: dict) -> dict:
    """Запускает код студента на тестах задачи в отдельном процессе с таймаутом.

    Возвращает агрегированный результат: сколько тестов пройдено, тип первой
    ошибки и вывод студента на упавшем тесте. Эталонный ответ НЕ возвращается —
    это защита от утечки решения через инструмент.
    """
    # Страж в коде: модель может проверять только код, присланный студентом
    # В ЭТОЙ сессии. Свои собственные «исправленные» варианты запускать
    # запрещено — иначе агент фабрикует успех вместо честной проверки.
    if args.code.strip() not in session.get("submitted_code", []):
        raise ToolError(
            "Этот код не присылал студент. Проверять можно только код из сообщений "
            "студента. Если хочешь показать идею исправления — опиши её словами."
        )

    task = TASKS.get(args.task_id)
    if task is None:
        raise ToolError(f"Задача '{args.task_id}' не найдена. {_known_tasks_hint()}")

    passed = 0
    first_failure = None
    for i, test in enumerate(task["tests"], start=1):
        try:
            proc = subprocess.run(
                [sys.executable, "-c", args.code],
                input=test["input"],
                capture_output=True,
                text=True,
                timeout=3,  # клиент не будет ждать вечно
            )
        except subprocess.TimeoutExpired:
            first_failure = {"test": i, "type": "timeout",
                             "message": "Программа не завершилась за 3 секунды (возможен бесконечный цикл)"}
            break

        actual = proc.stdout.strip()
        if proc.returncode != 0:
            # stderr режем до последней строки — не тащим traceback в контекст
            err_line = (proc.stderr.strip().splitlines() or ["unknown"])[-1]
            first_failure = {"test": i, "type": "runtime_error", "message": err_line}
            break
        if actual == test["expected"].strip():
            passed += 1
        else:
            # ВАЖНО: эталонный ответ сюда не кладём
            first_failure = {"test": i, "type": "wrong_answer",
                             "input": test["input"], "student_output": actual}
            break

    total = len(task["tests"])
    return {
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "first_failure": first_failure,
    }


def record_mistake(args: RecordMistakeArgs) -> dict:
    """Действие: пишет ошибку в профиль студента на диске.

    Идемпотентность: та же категория в той же задаче не дублируется,
    а увеличивает счётчик — повторный вызов безопасен.
    """
    if args.task_id not in TASKS:
        raise ToolError(f"Задача '{args.task_id}' не найдена. {_known_tasks_hint()}")

    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8")) if PROFILE_PATH.exists() else {"mistakes": []}
    for m in profile["mistakes"]:
        if m["task_id"] == args.task_id and m["category"] == args.category:
            m["count"] += 1
            m["note"] = args.note
            break
    else:
        profile["mistakes"].append(
            {"task_id": args.task_id, "category": args.category, "note": args.note, "count": 1}
        )
    PROFILE_PATH.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"saved": True, "total_mistakes_in_profile": len(profile["mistakes"])}


# ---------------------------------------------------------------- реестр и harness

TOOLS = {
    "get_task": {
        "description": "Возвращает условие учебной задачи по её id. Вызывай, когда нужно сверить решение студента с условием.",
        "args_model": GetTaskArgs,
        "fn": get_task,
    },
    "run_tests": {
        "description": "Запускает код студента на скрытых тестах задачи и возвращает, сколько тестов пройдено и где первая ошибка. "
                       "Эталонные ответы не раскрываются. Вызывай всегда, когда студент присылает код.",
        "args_model": RunTestsArgs,
        "fn": run_tests,
        # Инструменту нужен доступ к состоянию сессии (реестр кода студента)
        "needs_session": True,
    },
    "record_mistake": {
        "description": "Записывает ошибку студента в его долговременный профиль. "
                       "Вызывай один раз, когда ошибка точно установлена и разобрана.",
        "args_model": RecordMistakeArgs,
        "fn": record_mistake,
        # Действие с побочным эффектом: выполняется только после того,
        # как человек подтвердил конкретные параметры (паттерн из лекций 2 и 4:
        # в сервисе подтверждение приходит отдельным запросом /confirm)
        "requires_confirmation": True,
    },
}


def tool_schemas() -> list[dict]:
    """Схемы в формате OpenAI tools — это то, что видит модель."""
    schemas = []
    for name, tool in TOOLS.items():
        schema = tool["args_model"].model_json_schema()
        # pydantic кладёт описание полей внутрь properties — формат совместим
        schemas.append({
            "type": "function",
            "function": {"name": name, "description": tool["description"], "parameters": schema},
        })
    return schemas


def execute_tool(name: str, raw_args: dict, session: dict, confirmed: bool = False) -> dict:
    """Harness: проверить аргументы -> проверить подтверждение -> выполнить.

    Модель участвует только в выборе вызова; всё остальное делает этот код.
    Подтверждение действия устроено по лекции 4: модель заранее не знает
    решения человека — цикл агента сохраняет действие в state["pending"]
    и останавливается, а execute_tool вызывается с confirmed=True только
    после отдельного запроса /confirm от интерфейса.
    """
    _log_tool_call(name, raw_args)  # трассировка вызовов — в файл agent_trace.log
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": {"type": "unknown_tool", "message": f"Инструмента '{name}' нет",
                          "hint": f"Доступны: {list(TOOLS)}"}}
    try:
        args = tool["args_model"].model_validate(raw_args)
    except ValidationError as e:
        # Сообщение об ошибке пишем для модели: что не так и что допустимо
        first = e.errors()[0]
        return {"error": {"type": "validation", "field": ".".join(map(str, first["loc"])),
                          "message": first["msg"], "hint": "Исправь аргументы и повтори вызов"}}
    # Действие с побочным эффектом — только после подтверждения человеком.
    # Защита на случай, если кто-то вызовет execute_tool напрямую, минуя цикл.
    if tool.get("requires_confirmation") and not confirmed:
        return {"error": {"type": "confirmation_required",
                          "message": "Действие требует подтверждения человеком через /confirm"}}
    try:
        if tool.get("needs_session"):
            return {"result": tool["fn"](args, session)}
        return {"result": tool["fn"](args)}
    except ToolError as e:
        return {"error": {"type": "tool_error", "message": str(e)}}
    except Exception as e:  # неожиданное — тоже как данные, агент не должен падать
        return {"error": {"type": "internal", "message": f"{type(e).__name__}: {e}",
                          "hint": "Сообщи студенту, что проверка сейчас недоступна"}}
