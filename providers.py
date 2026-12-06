"""providers.py — выбор провайдера модели через конфиг (переменные окружения).

Правило курса: провайдер и модель задаются в конфиге, а не в коде.
Z.ai, Groq, OpenRouter и Ollama имеют OpenAI-совместимый API — клиент один,
меняются только base_url, ключ и имя модели.
GigaChat подключён через официальный SDK `gigachat` с небольшим адаптером,
потому что у него своя авторизация (ключ -> временный токен на 30 минут,
SDK обновляет его автоматически).

Переключение:
    export PROVIDER=zai          # GLM-4.5-Flash, бесплатно (нужен ключ)
    export PROVIDER=groq         # Llama и др., бесплатный лимит
    export PROVIDER=ollama       # локально, без ключа: ollama run qwen3:8b
    export PROVIDER=gigachat     # GigaChat через официальный SDK (нужен ключ)
Модель можно переопределить: export MODEL=...
"""

import json
import os
from types import SimpleNamespace

from openai import OpenAI

PROVIDERS = {
    "zai": {
        "base_url": "https://api.z.ai/api/paas/v4/",
        "model": "glm-4.5-flash",
        "key_env": "ZAI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "key_env": None,  # локальному серверу ключ не нужен
    },
}


# ------------------------------------------------------- адаптер GigaChat
# Адаптер нужен, чтобы agent.py работал с GigaChat так же, как с остальными
# провайдерами: client.chat.completions.create(...) -> choices[0].message.
# Отличия GigaChat, которые скрыты здесь:
#   - схемы инструментов передаются в поле "functions", а не "tools";
#   - вызов инструмента приходит в поле function_call (arguments — объектом);
#   - результат инструмента уходит ролью "function", а не "tool".

class _GigaMessage:
    """Сообщение ассистента в формате, который ждёт agent.py."""

    def __init__(self, content, tool_calls):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=False):
        dump = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            dump["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in self.tool_calls
            ]
        if exclude_none:
            dump = {k: v for k, v in dump.items() if v is not None}
        return dump


class _GigaCompletions:
    def __init__(self, giga, model):
        self._giga = giga
        self._model = model

    @staticmethod
    def _convert_messages(messages):
        """OpenAI-история -> сообщения GigaChat."""
        converted = []
        tool_names = {}  # tool_call_id -> имя инструмента (для роли "function")
        for m in messages:
            role = m.get("role")
            if role in ("system", "user"):
                converted.append({"role": role, "content": m.get("content") or ""})
            elif role == "assistant":
                calls = m.get("tool_calls") or []
                if calls:
                    # GigaChat поддерживает один вызов функции на сообщение
                    call = calls[0]
                    fn = call["function"]
                    tool_names[call["id"]] = fn["name"]
                    args = fn["arguments"]
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    converted.append({"role": "assistant", "content": m.get("content") or "",
                                      "function_call": {"name": fn["name"], "arguments": args}})
                else:
                    converted.append({"role": "assistant", "content": m.get("content") or ""})
            elif role == "tool":
                converted.append({"role": "function",
                                  "name": tool_names.get(m.get("tool_call_id"), ""),
                                  "content": m.get("content") or ""})
        return converted

    def create(self, model=None, messages=None, tools=None, tool_choice=None, **kwargs):
        payload = {"model": self._model, "messages": self._convert_messages(messages)}
        if tools:
            # {"type": "function", "function": {...}} -> просто {...}
            payload["functions"] = [t["function"] for t in tools]

        resp = self._giga.chat(payload)
        giga_msg = resp.choices[0].message

        tool_calls = []
        fc = getattr(giga_msg, "function_call", None)
        if fc:
            tool_calls.append(SimpleNamespace(
                id="call_1", type="function",
                function=SimpleNamespace(name=fc.name,
                                         arguments=json.dumps(fc.arguments, ensure_ascii=False)),
            ))
        message = _GigaMessage(giga_msg.content, tool_calls or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _GigaChatClient:
    """Клиент с интерфейсом openai.OpenAI, внутри — SDK gigachat."""

    def __init__(self, credentials: str, model: str):
        from gigachat import GigaChat  # импорт здесь: пакет нужен только для этого провайдера
        giga = GigaChat(
            credentials=credentials,
            scope="GIGACHAT_API_PERS",   # физическое лицо; для юрлица — GIGACHAT_API_B2B
            verify_ssl_certs=False,      # без установки сертификата Минцифры; для прода — True
            model=model,
        )
        self.chat = SimpleNamespace(completions=_GigaCompletions(giga, model))


# ------------------------------------------------------- выбор провайдера

def get_client_and_model():
    """Возвращает (client, model) для провайдера из переменной PROVIDER."""
    name = os.environ.get("PROVIDER", "zai").lower()

    if name == "gigachat":
        credentials = os.environ.get("GIGACHAT_CREDENTIALS")
        if not credentials:
            raise ValueError("Задайте ключ авторизации в переменной GIGACHAT_CREDENTIALS "
                             "(личный кабинет developers.sber.ru -> проект -> Авторизационные данные)")
        model = os.environ.get("MODEL", "GigaChat-2-Pro")
        return _GigaChatClient(credentials, model), model

    if name not in PROVIDERS:
        raise ValueError(f"Неизвестный PROVIDER={name}. Доступны: {list(PROVIDERS) + ['gigachat']}")

    cfg = PROVIDERS[name]
    # Ollama ключа не требует, но клиент OpenAI требует непустую строку
    api_key = os.environ.get(cfg["key_env"]) if cfg["key_env"] else "ollama"
    if not api_key:
        raise ValueError(f"Задайте ключ в переменной окружения {cfg['key_env']}")

    # Таймаут на каждый вызов модели (лекция 4): локальная модель на слабом
    # железе может думать долго, но не вечно — 120 секунд на один вызов.
    client = OpenAI(base_url=cfg["base_url"], api_key=api_key, timeout=120)
    model = os.environ.get("MODEL", cfg["model"])
    return client, model
