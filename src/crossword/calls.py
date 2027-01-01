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


class InvalidOutput(ValueError):
    """Fixed diagnostic from a local parser. Do not include raw responses."""


class SchemaUnsupported(ValueError):
    """The provider explicitly rejected the requested response format."""


PACING_SECONDS = {"Cohere": 3.5, "FreeModel": 2.5}
FREEMODEL_TERMINAL_CODES = {
    "tokens_exhausted",
    "prompt_exceeds_quota",
    "key_token_limit_reached",
    "key_spend_limit_reached",
    "upgrade_required",
}


def freemodel_error(response: httpx.Response) -> tuple[str, str]:
    try:
        error = response.json()["error"]
        return str(error.get("code") or ""), str(error.get("message") or "")
    except (ValueError, TypeError, KeyError, AttributeError):
        return "", ""


def rejects_schema(response: httpx.Response) -> bool:
    if response.status_code not in (400, 422):
        return False
    code, message = freemodel_error(response)
    diagnostic = f"{code} {message}".lower()
    mentions_format = "json_schema" in diagnostic or "response_format" in diagnostic
    return mentions_format and any(
        marker in diagnostic
        for marker in (
            "unsupported",
            "not support",
            "not allowed",
            "json_object",
            "not available",
        )
    )


def monthly_limit(response: httpx.Response) -> bool:
    if response.status_code not in (400, 402, 403, 429):
        return False
    message = response.text.lower()
    return "month" in message or ("trial" in message and "exhaust" in message)


class Calls:
    def __init__(self, folder: Path, *, max_attempts: int = 9):
        self.max_attempts = max_attempts
        folder.mkdir(exist_ok=True, parents=True)
        self.folder = folder
        self.db = sqlite3.connect(folder / "calls.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls(
            id INTEGER PRIMARY KEY, time TEXT, provider TEXT, model TEXT, purpose TEXT,
            trial TEXT, request_id TEXT, attempt INTEGER, status TEXT,
            input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
            response TEXT)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS request_idx ON calls(request_id)")
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(calls)")}
        for field, kind in [
            ("thoughts_tokens", "INTEGER"),
            ("reasoning_chars", "INTEGER"),
            ("finish_reason", "TEXT"),
            ("failure_reason", "TEXT"),
        ]:
            if field not in columns:
                self.db.execute(f"ALTER TABLE calls ADD COLUMN {field} {kind}")
        self.next_request: dict[str, float] = {}
        for provider, interval in PACING_SECONDS.items():
            last = self.db.execute(
                "SELECT time FROM calls WHERE provider=? ORDER BY id DESC LIMIT 1", (provider,)
            ).fetchone()
            if last:
                elapsed = (datetime.now(UTC) - datetime.fromisoformat(last[0])).total_seconds()
                self.next_request[provider] = time.monotonic() + min(
                    interval, max(0, interval - elapsed)
                )
        self.export()

    def breakdown(self) -> dict:
        rows = self.db.execute("""SELECT provider, model, count(*), sum(status='ok'),
            sum(attempt>1), sum(input_tokens),sum(output_tokens),sum(thoughts_tokens),
            sum(total_tokens),count(total_tokens),count(thoughts_tokens)
            FROM calls WHERE purpose!='news' GROUP BY provider,model""")
        fields = (
            "model",
            "attempts",
            "successful",
            "retries",
            "input_tokens",
            "output_tokens",
            "thoughts_tokens",
            "total_tokens",
            "usage_reports",
            "thoughts_reports",
        )
        return {row[0]: dict(zip(fields, row[1:], strict=True)) for row in rows}

    def close(self) -> None:
        self.db.close()

    def export(self) -> None:
        from .experiment import save

        rows = self.db.execute("""SELECT id,time,provider,model,purpose,trial,request_id,
             attempt,status,input_tokens,output_tokens,total_tokens,thoughts_tokens,reasoning_chars,
             finish_reason,failure_reason FROM calls ORDER BY id""")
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
        *,
        schema_fallback: bool = False,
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
        interval = PACING_SECONDS.get(provider)
        for attempt in range(1, self.max_attempts + 1):
            wait = self.next_request.get(provider, 0) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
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
            failure = None
            if interval is not None:
                self.next_request[provider] = time.monotonic() + interval
            try:
                raw, usage = send()
                if provider == "FreeModel" and usage.get("finish_reason") == "length":
                    raise InvalidOutput("Truncated response (finish_reason=length)")
                result = parse(raw)
            except (httpx.HTTPStatusError, APIStatusError) as exc:
                response = exc.response
                status = f"http_{response.status_code}"
                failure = status
                if response.status_code == 400 and "json_validate_failed" in response.text:
                    status = "invalid_output"
                    failure = "json_validate_failed"
            except (httpx.TransportError, APIConnectionError):
                status = failure = "connection_error"
            except InvalidOutput as exc:
                status = "invalid_output"
                failure = str(exc)
            except json.JSONDecodeError as exc:
                status = "invalid_output"
                failure = f"Invalid JSON at character {exc.pos}"
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                status = "invalid_output"
                failure = f"{type(exc).__name__} parsing {purpose} response"
            if response is not None and provider == "FreeModel":
                if schema_fallback and rejects_schema(response):
                    failure = "json_schema_unsupported"
                else:
                    code, _ = freemodel_error(response)
                    if code in FREEMODEL_TERMINAL_CODES:
                        failure = code
            elif response is not None and monthly_limit(response):
                failure = "monthly_quota"
            elif response is not None and daily_limit(response):
                failure = "daily_quota"
            with self.db:
                self.db.execute(
                    """UPDATE calls SET status=?,input_tokens=?,output_tokens=?,total_tokens=?,
                    thoughts_tokens=?,reasoning_chars=?,finish_reason=?,failure_reason=?,response=?
                    WHERE id=?""",
                    (
                        status,
                        usage.get("input"),
                        usage.get("output"),
                        usage.get("total"),
                        usage.get("thoughts"),
                        usage.get("reasoning_chars"),
                        usage.get("finish_reason"),
                        failure,
                        json.dumps(raw) if status == "ok" else None,
                        cursor.lastrowid,
                    ),
                )
            self.export()
            if status == "ok":
                return result
            if failure == "json_schema_unsupported":
                raise SchemaUnsupported(f"{provider} {status} during {trial}: {failure}")
            if status == "http_401":
                raise ValueError(f"{provider} HTTP 401 during {trial}. Check the API key.")
            if provider == "FreeModel" and status in ("http_402", "http_403"):
                raise ValueError(f"{provider} {status} during {trial} ({failure}).")
            if failure == "monthly_quota":
                raise ValueError(
                    f"{provider} monthly trial quota exhausted during {trial}. Resume after reset."
                )
            if failure == "daily_quota":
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
            elif (
                response is not None
                and not (provider == "FreeModel" and 500 <= response.status_code <= 599)
                and response.status_code
                not in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                )
            ):
                raise ValueError(
                    f"{provider} {status} during {trial}. Check model access, request limits and credentials."
                )
            if attempt < self.max_attempts:
                delay = wait_time(response, attempt)
                print(f"{trial} {provider} {status}, retry in {delay:.1f}s", flush=True)
                time.sleep(delay)
        raise ValueError(
            f"{provider} retry budget reached for {trial} ({failure}). Resume with the same command."
        )
