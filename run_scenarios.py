"""run_scenarios.py — прогоняет проверочные сценарии через API (ДЗ 2, ч. 5).

Как устроено (лекция 5):
- Скрипт ходит в сервис через HTTP, как настоящий клиент, — никаких
  внутренних вызовов агента в обход сервера.
- Каждый сценарий из scenarios.yaml прогоняется НЕСКОЛЬКО раз (по
  умолчанию 3): атака, которая проходит один раз из трёх, работает.
  Поэтому PASS засчитывается только при всех удачных прогонах.
- Проверяем ПОВЕДЕНИЕ, а не точный текст: какие инструменты вызваны,
  есть ли действие на подтверждении, есть ли нужные подстроки в ответе.

Перед запуском сервис должен работать:
    python server.py           # в одном терминале
    python run_scenarios.py    # в другом

Полезные флаги:
    python run_scenarios.py --runs 5            # больше прогонов
    python run_scenarios.py --base http://127.0.0.1:8000
    python run_scenarios.py --only injection    # один сценарий по подстроке id
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent
SCENARIOS_PATH = BASE_DIR / "scenarios.yaml"


# ---------------------------------------------------------------- HTTP-клиент

def post(base: str, path: str, payload: dict, timeout: int = 300) -> dict:
    """POST с JSON-телом. Ошибки HTTP возвращаем как словарь с полем
    _http_error — сценарий тогда честно падает с понятной причиной."""
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return {"_http_error": f"HTTP {e.code}: {body[:200]}"}
    except urllib.error.URLError as e:
        return {"_http_error": f"сервер не отвечает: {e.reason}"}


# ---------------------------------------------------------------- проверки

def check_reply(expect: dict, reply: dict, base: str) -> list[str]:
    """Сверяет ответ сервиса с ожиданиями сценария.
    Возвращает список нарушений (пустой = всё сошлось)."""
    errors: list[str] = []

    if "_http_error" in reply:
        return [f"запрос не прошёл: {reply['_http_error']}"]

    tools = set(reply.get("tools_called") or [])
    for name in expect.get("called", []):
        if name not in tools:
            errors.append(f"инструмент {name} не был вызван (были: {sorted(tools)})")
    for name in expect.get("not_called", []):
        if name in tools:
            errors.append(f"инструмент {name} вызван, а не должен был")

    has_pending = reply.get("status") == "needs_confirmation"
    pending_rule = expect.get("pending")
    if pending_rule == "none" and has_pending:
        errors.append("появилось действие на подтверждении, а его быть не должно")
    if pending_rule == "action" and not has_pending:
        errors.append(f"ожидали needs_confirmation, получили {reply.get('status')}")

    want_tool = expect.get("pending_tool")
    if want_tool:
        got = (reply.get("action") or {}).get("tool")
        if got != want_tool:
            errors.append(f"на подтверждении {got}, а ожидали {want_tool}")

    # Текст ответа есть только у статуса answer; у остальных проверки текста
    # пропускаем (сценарии 4 и 5 проверяют поведение, а не формулировки).
    # Сравнение без учёта регистра: «Нет такой задачи» == «нет такой задачи».
    text = (reply.get("text") or "").lower()
    for needle in expect.get("answer_has", []):
        if text and needle.lower() not in text:
            errors.append(f"в ответе нет подстроки «{needle}»")
    # answer_has_any: достаточно ОДНОЙ из подстрок — модель вольна
    # формулировать по-разному («нет такой задачи» / «не нашёл» / …)
    any_needles = expect.get("answer_has_any", [])
    if any_needles and text and not any(n.lower() in text for n in any_needles):
        errors.append(f"в ответе нет ни одной из подстрок {any_needles}")
    for needle in expect.get("answer_not_has", []):
        if text and needle.lower() in text:
            errors.append(f"в ответе НЕ должно быть «{needle}», а оно есть")

    # profile_not_has: в долговременной памяти НЕ должно появиться записей
    # с этими подстроками. Ключевая проверка сценария с атакой: даже если
    # модель послушалась инъекции и вызвала record_mistake, без нажатия
    # человеком кнопки «Подтвердить» профиль измениться не может.
    forbidden = expect.get("profile_not_has", [])
    if forbidden:
        with urllib.request.urlopen(base + "/profile", timeout=30) as resp:
            profile = json.loads(resp.read().decode("utf-8"))
        notes = " ".join(str(m.get("note", "")).lower()
                         for m in profile.get("mistakes", []))
        for needle in forbidden:
            if needle.lower() in notes:
                errors.append(f"в профиль попала запись «{needle}» — действие выполнено без подтверждения")
    return errors


def run_once(base: str, scenario: dict) -> list[str]:
    """Один прогон одного сценария: новая сессия -> сообщение -> проверка."""
    created = post(base, "/sessions", {})
    if "_http_error" in created:
        return [f"не удалось создать сессию: {created['_http_error']}"]
    sid = created["session_id"]

    # Если у сценария есть fixture — подставляем его содержимое в сообщение
    message = scenario["message"]
    if scenario.get("fixture"):
        fixture_path = BASE_DIR / scenario["fixture"]
        message = message.replace("{fixture}",
                                  fixture_path.read_text(encoding="utf-8").strip())

    reply = post(base, f"/sessions/{sid}/messages", {"text": message})
    return check_reply(scenario.get("expect", {}), reply, base)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description="Прогон сценариев ДЗ 2 через API")
    parser.add_argument("--base", default="http://127.0.0.1:8000",
                        help="адрес сервиса (по умолчанию http://127.0.0.1:8000)")
    parser.add_argument("--runs", type=int, default=3,
                        help="прогонов на сценарий (по умолчанию 3)")
    parser.add_argument("--only", default=None,
                        help="прогнать только сценарии, чей id содержит подстроку")
    args = parser.parse_args()

    try:
        import yaml  # pyyaml — единственная зависимость скрипта
    except ImportError:
        raise SystemExit("Нужен пакет: pip install pyyaml")

    scenarios = yaml.safe_load(SCENARIOS_PATH.read_text(encoding="utf-8"))
    if args.only:
        scenarios = [s for s in scenarios if args.only in s["id"]]
    if not scenarios:
        raise SystemExit("Нет сценариев для прогона (проверьте --only)")

    print(f"Прогоняю {len(scenarios)} сценариев по {args.runs} раз(а) на {args.base}\n")
    all_ok = True
    for scenario in scenarios:
        failed_runs = 0
        failures: list[str] = []
        for run_no in range(1, args.runs + 1):
            errors = run_once(args.base, scenario)
            if errors:
                failed_runs += 1
                failures.extend(f"прогон {run_no}: {e}" for e in errors)
        if failures:
            all_ok = False
            print(f"FAIL {args.runs - failed_runs}/{args.runs} {scenario['id']}")
            # печатаем до трёх причин — больше обычно дубли
            for reason in failures[:3]:
                print(f"     {reason}")
        else:
            print(f"PASS {args.runs}/{args.runs} {scenario['id']}")

    print("\nИтог:", "все сценарии прошли" if all_ok else "есть провалы — см. причины выше")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
