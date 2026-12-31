"""Durable requests. A trial ID distinguishes independent plays of the same board."""

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError


def wait_time(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        delay = response.headers.get("retry-after", "").strip()
        if re.fullmatch(r"\d+(?:\.\d+)?", delay):
            return float(delay)
        if delay:
            try:
                return max(0, parsedate_to_datetime(delay).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
        match = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', response.text)
        if match:
            return float(match[1])
    return min(60, 2**attempt)


def daily_limit(response: httpx.Response) -> bool:
    if response.status_code not in (402, 429):
        return False
    message = response.text.lower()
    return any(
        tag in message
        for tag in (
            "per day",
            "per_day",
            "perday",
            "daily",
            "per-day",
            "per 24 hours",
            "requests/day",
            "tokens/day",
            "(tpd)",
            "(rpd)",
        )
    )


class Calls:
    def __init__(self, folder: Path):
        folder.mkdir(exist_ok=True, parents=True)
        self.folder = folder
        self.db = sqlite3.connect(folder / "calls.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls(
            id INTEGER PRIMARY KEY, time TEXT, provider TEXT, model TEXT, purpose TEXT,
            trial TEXT, request_id TEXT, attempt INTEGER, status TEXT,
            input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
            response TEXT)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS request_idx ON calls(request_id)")
        self.export()

    def close(self) -> None:
        self.db.close()

    def export(self) -> None:
        from .experiment import save

        rows = self.db.execute("""SELECT id,time,provider,model,purpose,trial,request_id,
             attempt,status,input_tokens,output_tokens,total_tokens FROM calls ORDER BY id""")
        fields = [col[0] for col in rows.description]
        save(
            self.folder / "calls.jsonl",
            "".join(json.dumps(dict(zip(fields, row, strict=True))) + "\n" for row in rows),
        )

    def call(
        self,
        provider: str,
        model: str,
        purpose: str,
        trial: str,
        payload: dict,
        send: Callable[[], tuple[Any, dict]],
        parse: Callable[[Any], Any],
    ) -> Any:
        identity = json.dumps([provider, model, purpose, trial, payload], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        cached = self.db.execute(
            "SELECT response FROM calls WHERE request_id=? AND status='ok'", (key,)
        ).fetchone()
        if cached:
            return parse(json.loads(cached[0]))
        prior = self.db.execute(
            "SELECT count(*) FROM calls WHERE request_id=?", (key,)
        ).fetchone()[0]
        malformed = 0
        for attempt in range(1, 10):
            with self.db:
                cursor = self.db.execute(
                    """INSERT INTO calls(time,provider,model,purpose,trial,request_id,attempt,status)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        datetime.now(UTC).isoformat(),
                        provider,
                        model,
                        purpose,
                        trial,
                        key,
                        prior + attempt,
                        "started",
                    ),
                )
            usage: dict = {}
            response = None
            status = "ok"
            raw = None
            try:
                raw, usage = send()
                result = parse(raw)
            except (httpx.HTTPStatusError, APIStatusError) as exc:
                response = exc.response
                status = f"http_{response.status_code}"
                if response.status_code == 400 and "json_validate_failed" in response.text:
                    status = "invalid_output"
            except (httpx.TransportError, APIConnectionError):
                status = "connection_error"
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                status = "invalid_output"
            with self.db:
                self.db.execute(
                    """UPDATE calls SET status=?,input_tokens=?,output_tokens=?,total_tokens=?,response=? WHERE id=?""",
                    (
                        status,
                        usage.get("input"),
                        usage.get("output"),
                        usage.get("total"),
                        json.dumps(raw) if status == "ok" else None,
                        cursor.lastrowid,
                    ),
                )
            self.export()
            if status == "ok":
                return result
            if response is not None and daily_limit(response):
                raise ValueError(
                    f"{provider} daily quota exhausted during {trial}. Rerun the same command after reset."
                )
            if response is not None and response.status_code == 402:
                raise ValueError(
                    f"{provider} quota or credit limit reached during {trial} (HTTP 402). "
                    "Check available credits and resume after reset."
                )
            if status == "invalid_output":
                malformed += 1
                if malformed >= 3:
                    raise ValueError(
                        f"{provider} returned invalid {purpose} results three times for {trial}. Resume to retry."
                    )
            elif response is not None and response.status_code not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise ValueError(
                    f"{provider} {status} during {trial}. Check model access, request limits and credentials."
                )
            if attempt < 9:
                delay = wait_time(response, attempt)
                print(f"{trial} {provider} {status}, retry in {delay:.1f}s", flush=True)
                time.sleep(delay)
        raise ValueError(
            f"{provider} retry budget reached for {trial}. Resume with the same command."
        )
