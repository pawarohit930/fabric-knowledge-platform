"""Access code check and a daily question budget shared by all visitors (protects the Azure OpenAI bill)."""
import datetime
import hmac
import json
import os
import threading

_LOCK = threading.Lock()


def _path() -> str:
    return os.environ.get("STATE_PATH", "/data/usage.json")


def check_password(supplied: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(supplied.encode(), expected.encode())


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _load() -> dict:
    try:
        with open(_path()) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    if d.get("date") != _today():
        d = {"date": _today(), "count": 0}
    return d


def _save(d: dict) -> None:
    os.makedirs(os.path.dirname(_path()) or ".", exist_ok=True)
    tmp = _path() + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, _path())


def used_today() -> int:
    with _LOCK:
        return _load()["count"]


def consume(daily_limit: int) -> bool:
    """Count one question. False when today's budget is spent."""
    with _LOCK:
        d = _load()
        if d["count"] >= daily_limit:
            return False
        d["count"] += 1
        _save(d)
        return True
