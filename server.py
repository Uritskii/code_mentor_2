"""server.py — HTTP-сервис поверх агента (требования ДЗ 2, лекция 4).

Архитектура (тонкий API-слой -> harness -> модель):
- FastAPI отвечает на запросы, проверяет вход и права, логики агента в нём нет;
- agent.py ничего не знает про HTTP — его можно тестировать без сервера;
- состояние диалогов хранится в SQLite-файле sessions.db и ПЕРЕЖИВАЕТ
  перезапуск сервиса (проверка: перезапустите сервер посреди диалога
  и продолжите разговор — история и pending на месте);
- подтверждение действия приходит отдельным запросом POST /confirm,
  фраза «да, подтверждаю» в чате подтверждением не считается.

Запуск одной командой:
    python server.py
после чего интерфейс открывается в браузере: http://127.0.0.1:8000
"""

import json
import os
import queue
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import PendingError, confirm_turn, new_state, run_turn
from providers import get_client_and_model
from tools import PROFILE_PATH, TASKS

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "sessions.db"      # хранилище состояния (лекция 3: файл/SQLite)
STATIC_DIR = BASE_DIR / "static"

# Сколько шагов цикла агента на один запрос (лимит задаёт код, не модель)
MAX_STEPS = int(os.environ.get("MAX_STEPS", "6"))


# ---------------------------------------------------------------- хранилище

class SessionStore:
    """SQLite-хранилище состояния: одна строка = один диалог.

    Поле version — оптимистичная блокировка из лекции 4: сохраняем,
    только если версия в базе та же, что мы загружали. Два одновременных
    запроса в одну сессию не затрут друг друга — второй получит 409.
    """

    def __init__(self, path: Path):
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "  id TEXT PRIMARY KEY,"
            "  data TEXT NOT NULL,"
            "  version INTEGER NOT NULL DEFAULT 0,"
            "  updated_at TEXT NOT NULL"
            ")"
        )
        self._conn.commit()

    def create(self, state: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (id, data, version, updated_at) VALUES (?, ?, 0, datetime('now'))",
                (state["session_id"], json.dumps(state, ensure_ascii=False)),
            )
            self._conn.commit()

    def load(self, session_id: str) -> Optional[tuple[dict, int]]:
        """Возвращает (состояние, версия) или None, если сессии нет."""
        with self._lock:
            row = self._conn.execute(
                "SELECT data, version FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), row[1]

    def save(self, state: dict, expected_version: int) -> None:
        """Checkpoint после хода агента (лекция 3: сохранять после каждого шага).

        Если версия в базе не совпала — кто-то успел раньше, это конфликт.
        """
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sessions SET data = ?, version = version + 1, updated_at = datetime('now') "
                "WHERE id = ? AND version = ?",
                (json.dumps(state, ensure_ascii=False), state["session_id"], expected_version),
            )
            self._conn.commit()
        if cur.rowcount == 0:
            raise ConflictError("Сессия изменилась параллельным запросом")


class ConflictError(Exception):
    """Гонка двух запросов за одну сессию — клиенту отвечаем 409."""


# На всякий случай: в одной сессии одновременно работает только один запрос
# (лекция 4: «в одной сессии работает один запрос, второй получает 409»)
_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()


def session_lock(session_id: str) -> threading.Lock:
    with _session_locks_guard:
        return _session_locks.setdefault(session_id, threading.Lock())


store = SessionStore(DB_PATH)
app = FastAPI(title="Code Mentor", docs_url=None, redoc_url=None, openapi_url=None)


def _warm_up_model() -> None:
    """Разогрев локальной модели при старте сервиса.

    Первый запрос к Ollama грузит модель в память (иногда 10–30 секунд) —
    без разогрева эта пауза попадала бы в первый ответ студенту.
    Делаем пустой запрос в фоне; если модель недоступна — просто первый
    ответ будет медленнее, сервису это не мешает.
    """
    if os.environ.get("PROVIDER", "ollama") != "ollama":
        return

    def ping() -> None:
        try:
            client, model = get_client_and_model()
            client.chat.completions.create(
                model=model, max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
            )
        except Exception:
            pass  # разогрев — оптимизация, а не требование

    threading.Thread(target=ping, daemon=True).start()


_warm_up_model()


# ---------------------------------------------------------------- схемы запросов

class MessageIn(BaseModel):
    # Проверка на входе ещё до вызова модели (лекция 4):
    # слишком длинное сообщение получит 422 автоматически
    text: str = Field(min_length=1, max_length=4000)


class ConfirmIn(BaseModel):
    action_id: str
    decision: Literal["approve", "reject"]


# ---------------------------------------------------------------- helpers

def _public_history(state: dict) -> list[dict]:
    """История для интерфейса: только реплики студента и наставника.

    Служебные сообщения harness (напоминания, результаты подтверждений)
    и tool-сообщения наружу не отдаём.
    """
    public = []
    for m in state["messages"]:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "user" and not content.startswith("["):  # служебные скрываем
            public.append({"role": "user", "content": content})
        elif role == "assistant" and content:
            public.append({"role": "assistant", "content": content})
    return public


def _unwrap_data(content: str) -> str:
    """Достаёт JSON из разметки «данные, не команды» (лекция 5),
    которой агент оборачивает результаты инструментов в контексте."""
    match = re.search(r"<data-[0-9a-f]+ source='[^']*'>\n(.*?)\n</data-[0-9a-f]+>",
                      content or "", re.DOTALL)
    return match.group(1) if match else (content or "")


def _last_tests(state: dict) -> Optional[dict]:
    """Последний результат run_tests из истории — для индикатора
    прогресса в интерфейсе. Эталонных ответов там нет по построению."""
    for m in reversed(state["messages"]):
        if m.get("role") != "tool":
            continue
        try:
            payload = json.loads(_unwrap_data(m.get("content") or "{}"))
        except json.JSONDecodeError:
            continue
        result = payload.get("result")
        if isinstance(result, dict) and "passed" in result and "total" in result:
            return {"passed": result["passed"], "total": result["total"],
                    "all_passed": result["all_passed"]}
    return None


def _tools_called(state: dict) -> list[str]:
    """Какие инструменты вызывались за диалог (без повторов, в порядке
    первого вызова). Имена инструментов — не секрет; эта метка нужна
    проверочным сценариям ДЗ 2 (часть 5: «вызван X, не вызван Y»)."""
    names: list[str] = []
    for m in state["messages"]:
        for call in (m.get("tool_calls") or []):
            name = (call.get("function") or {}).get("name")
            if name and name not in names:
                names.append(name)
    return names


def _with_meta(state: dict, reply: dict) -> dict:
    """Добавляет к ответу агента метаданные для интерфейса и сценариев."""
    reply["request_id"] = "r_" + uuid.uuid4().hex[:6]
    reply["tools_called"] = _tools_called(state)
    tests = _last_tests(state)
    if tests:
        reply["tests"] = tests
    return reply


# ---------------------------------------------------------------- endpoints (лекция 4)

@app.get("/health")
def health():
    """Служебный endpoint: жив ли сервис и какой провайдер настроен."""
    return {"status": "ok", "provider": os.environ.get("PROVIDER", "zai")}


@app.post("/sessions")
def create_session():
    """Новый диалог = новая сессия (лекция 3: новый диалог — новая сессия)."""
    state = new_state("s_" + uuid.uuid4().hex[:6])
    store.create(state)
    return {"session_id": state["session_id"]}


@app.get("/sessions/{sid}")
def get_session(sid: str):
    """Показывает состояние диалога: историю и ожидающее действие."""
    loaded = store.load(sid)
    if loaded is None:
        raise HTTPException(404, "Сессия не найдена")
    state, _version = loaded
    return {
        "session_id": sid,
        "created_at": state["created_at"],
        "history": _public_history(state),
        "pending": state["pending"],
    }


@app.post("/sessions/{sid}/messages")
def send_message(sid: str, msg: MessageIn):
    """Принимает сообщение студента и запускает цикл агента.

    def, а не async def (лекция 4): клиент модели синхронный, с async def
    один долгий вызов модели остановил бы весь сервис.
    """
    lock = session_lock(sid)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "В этой сессии уже выполняется запрос — дождитесь ответа")
    try:
        loaded = store.load(sid)
        if loaded is None:
            raise HTTPException(404, "Сессия не найдена")
        state, version = loaded
        try:
            reply = run_turn(state, msg.text, MAX_STEPS)
        except Exception as e:
            # Модель недоступна/ошиблась — отвечаем честной ошибкой,
            # сервис не падает (ошибка как данные, лекция 2)
            reply = {"status": "error", "code": "llm_unavailable",
                     "message": f"Модель сейчас недоступна: {type(e).__name__}: {e}"}
        try:
            store.save(state, version)  # checkpoint после хода
        except ConflictError as e:
            raise HTTPException(409, str(e))
        return _with_meta(state, reply)
    finally:
        lock.release()


@app.post("/sessions/{sid}/messages/stream")
def send_message_stream(sid: str, msg: MessageIn):
    """То же, что POST /messages, но с живым прогрессом (SSE).

    Модель думает долго — особенно локальная. Пока цикл агента работает,
    сервер шлёт события (формат SSE, по строке на событие):
        data: {"type": "step", "n": 2, "max": 6}   — модель пошла на шаг
        data: {"type": "tool", "name": "run_tests"} — вызван инструмент
        data: {"type": "pending", "tool": "..."}    — ждём подтверждения
        data: {"type": "result", "reply": {...}}    — финальный ответ
    Интерфейс показывает их в индикаторе «наставник печатает»: ожидание
    становится понятным, а воспринимаемая скорость выше.
    Цикл работает в фоновом потоке: соединение остаётся открытым,
    а сервер продолжает обслуживать другие запросы.
    """
    lock = session_lock(sid)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "В этой сессии уже выполняется запрос — дождитесь ответа")
    loaded = store.load(sid)
    if loaded is None:
        lock.release()
        raise HTTPException(404, "Сессия не найдена")
    state, version = loaded
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            reply = run_turn(state, msg.text, MAX_STEPS, on_event=events.put)
        except Exception as e:
            reply = {"status": "error", "code": "llm_unavailable",
                     "message": f"Модель сейчас недоступна: {type(e).__name__}: {e}"}
        try:
            store.save(state, version)  # checkpoint после хода
        except ConflictError:
            reply = {"status": "error", "code": "conflict",
                     "message": "Сессия изменилась параллельным запросом — повторите"}
        events.put({"type": "result", "reply": _with_meta(state, reply)})
        lock.release()

    threading.Thread(target=work, daemon=True).start()

    def gen():
        yield ": соединение открыто\n\n"  # SSE-комментарий: клиент видит старт сразу
        while True:
            event = events.get()          # ждём следующее событие из потока агента
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "result":
                break

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/sessions/{sid}/confirm")
def confirm(sid: str, body: ConfirmIn):
    """Решение человека по карточке подтверждения — отдельным запросом."""
    lock = session_lock(sid)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "В этой сессии уже выполняется запрос — дождитесь ответа")
    try:
        loaded = store.load(sid)
        if loaded is None:
            raise HTTPException(404, "Сессия не найдена")
        state, version = loaded
        try:
            reply = confirm_turn(state, body.action_id, body.decision, MAX_STEPS)
        except PendingError as e:
            # Номер не сошёлся или срок истёк — ничего не выполняем (лекция 4)
            raise HTTPException(409, str(e))
        except Exception as e:
            reply = {"status": "error", "code": "llm_unavailable",
                     "message": f"Модель сейчас недоступна: {type(e).__name__}: {e}"}
        try:
            store.save(state, version)
        except ConflictError as e:
            raise HTTPException(409, str(e))
        return _with_meta(state, reply)
    finally:
        lock.release()


@app.get("/tasks")
def list_tasks():
    """Каталог задач для интерфейса.

    ВАЖНО: тесты и разборы ошибок сюда не входят — эталонные ответы
    не покидают сервер ни в каком виде (архитектурная защита от утечки).
    """
    return [
        {"id": t["id"], "title": t["title"], "statement": t["statement"],
         "difficulty": t.get("difficulty", ""), "source": t.get("source", "")}
        for t in TASKS.values()
    ]


@app.get("/profile")
def get_profile():
    """Долговременная память: профиль типичных ошибок студента.
    Студент может посмотреть, что о нём записано (лекция 3)."""
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"mistakes": []}


# Статика (интерфейс) монтируется ПОСЛЕДНЕЙ — сначала API-маршруты.
# GET / отдаёт static/index.html.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Code Mentor слушает: http://127.0.0.1:{port}")
    print("Состояние диалогов: sessions.db (переживает перезапуск сервиса)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
