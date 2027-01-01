import json

import httpx
import pytest
import respx
from typer.testing import CliRunner

from crossword.calls import Calls
from crossword.cli import app
from crossword.live import (
    BASE,
    CREATE_SCHEMA,
    FREEMODEL,
    FREEMODEL_URL,
    FreeModelCreator,
    connect,
)

URL = FREEMODEL_URL + "/chat/completions"


def completion(content, finish="stop"):
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "content": content,
                    "role": "assistant",
                    "reasoning_content": "private reasoning text",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 18,
            "completion_tokens": 10,
            "total_tokens": 28,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }


def raw_candidate(candidate):
    return json.dumps(
        {
            "items": [
                {
                    "index": 0,
                    "topic": candidate.article.topic,
                    **candidate.model_dump(exclude={"article"}),
                }
            ]
        }
    )


@pytest.mark.parametrize("fenced", [False, True])
@respx.mock
def test_request(tmp_path, pool, fenced):
    c = pool[0]
    raw = raw_candidate(c)
    if fenced:
        raw = "```json\n" + raw + "\n```"
    route = respx.post(URL).respond(200, json=completion(raw))
    with_calls = Calls(tmp_path)
    creator = FreeModelCreator("dummy", with_calls)
    assert creator.propose([c.article], "x") == [c]
    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer dummy"
    body = json.loads(request.content)
    assert (
        body["model"] == FREEMODEL and body["temperature"] == 0 and body["max_tokens"] == 16384
    )
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "crossword_candidates",
            "strict": True,
            "schema": CREATE_SCHEMA,
        },
    }
    assert with_calls.db.execute(
        "select input_tokens,output_tokens,total_tokens,thoughts_tokens,finish_reason,reasoning_chars from calls"
    ).fetchone() == (18, 10, 28, 3, "stop", len("private reasoning text"))
    assert "private reasoning text" not in (tmp_path / "calls.jsonl").read_text()


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "invalid_api_key"),
        (402, "tokens_exhausted"),
        (402, "prompt_exceeds_quota"),
        (402, "key_token_limit_reached"),
        (403, "upgrade_required"),
    ],
)
@respx.mock
def test_terminal_status(tmp_path, pool, status, code):
    route = respx.post(URL).respond(
        status, json={"error": {"code": code, "message": "failure"}}
    )
    with pytest.raises(ValueError, match=f"http_{status}|HTTP {status}"):
        FreeModelCreator("dummy", Calls(tmp_path)).propose([pool[0].article], "x")
    assert route.call_count == 1
    if status != 401:
        assert code in (tmp_path / "calls.jsonl").read_text()


@respx.mock
def test_fallback_pacing_and_truncation(tmp_path, pool, monkeypatch):
    now = [100.0]
    waits: list[float] = []

    def sleep(delay):
        waits.append(delay)
        now[0] += delay

    monkeypatch.setattr("crossword.calls.time.monotonic", lambda: now[0])
    monkeypatch.setattr("crossword.calls.time.sleep", sleep)
    c = pool[0]
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(422, json={"error": {"message": "json_schema is not supported"}}),
            httpx.Response(200, json=completion(raw_candidate(c), "length")),
            httpx.Response(
                429, headers={"Retry-After": "4"}, json={"error": {"code": "free_tpm_limit"}}
            ),
            httpx.Response(529, json={"error": {"code": "upstream_capacity_exhausted"}}),
            httpx.Response(200, json=completion(raw_candidate(c))),
        ]
    )
    calls = Calls(tmp_path)
    creator = FreeModelCreator("dummy", calls, model="deepseek-v4.1-flash-1017")
    assert creator.propose([c.article], "x") == [c]
    assert [
        json.loads(call.request.content)["response_format"]["type"] for call in route.calls
    ] == ["json_schema"] + ["json_object"] * 4
    assert {json.loads(call.request.content)["model"] for call in route.calls} == {
        "deepseek-v4.1-flash-1017"
    }
    assert waits == [2.5, 2, 0.5, 4, 8]
    assert calls.db.execute(
        "select status from calls where finish_reason='length'"
    ).fetchone() == ("invalid_output",)


@pytest.mark.parametrize("mode", ["pass", "schema", "malformed", "length", "empty", "wrong"])
@respx.mock
def test_probe_gate(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    for key in (
        "COHERE_API_KEY",
        "COHERE_MODEL",
        "FREEMODEL_IN_API_KEY",
        "FREEMODEL_IN_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "  FREEMODEL_IN_API_KEY = sample-key   \nCOHERE_API_KEY = dummy\nFREEMODEL_IN_MODEL = grok-4.7\n"
    )
    calls = Calls(tmp_path / "selection")
    assert connect(calls, require_news=False)[1].model == "grok-4.7"
    assert connect(calls, require_news=False, creator_model="override")[1].model == "override"
    option: list[str] = []

    def create(request):
        assert request.headers["authorization"] == "Bearer sample-key"
        body = json.loads(request.content)
        assert body["model"] == FREEMODEL
        article = json.loads(body["messages"][1]["content"])["articles"][0]
        answer = article["title"].split()[0].upper()
        option.append(answer)
        raw = {
            "items": [
                {
                    "index": 0,
                    "topic": "sports",
                    "answer": answer,
                    "evidence": article["title"],
                    "direct": "First clue",
                    "indirect": "Second clue",
                }
            ]
        }
        if mode == "schema":
            return httpx.Response(400, json={"error": {"message": "unsupported json_schema"}})
        if mode == "malformed":
            raw["items"][0]["index"] = True
        return httpx.Response(
            200, json=completion(json.dumps(raw), "length" if mode == "length" else "STOP")
        )

    def play(_):
        guesses = [] if mode == "empty" else [option[0], "X"] if mode == "wrong" else option
        return httpx.Response(
            200,
            json=completion(
                json.dumps({"items": [{"word": "1A", "options": guesses, "confidence": 0.5}]})
            ),
        )

    creator = respx.post(URL).mock(side_effect=create)
    player = respx.post(BASE + "/chat/completions").mock(side_effect=play)
    result = CliRunner().invoke(app, ["probe", "--creator-model", FREEMODEL])
    assert result.exit_code == (0 if mode == "pass" else 1), (result.output, result.exception)
    assert creator.call_count == 1
    assert player.call_count == int(mode in ("pass", "empty", "wrong"))
