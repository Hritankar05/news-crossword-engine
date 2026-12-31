import json
from datetime import date

import httpx
import pytest
import respx

from crossword.calls import Calls, wait_time
from crossword.live import (
    MODEL,
    NEWS_URL,
    Gemini,
    GroqModel,
    News,
    parse_candidates,
    parse_guesses,
)
from crossword.play import reading
from crossword.policy import Policy


@respx.mock
def test_collect_full_articles_and_filter_dates(tmp_path, monkeypatch):
    monkeypatch.setattr("crossword.live.time.sleep", lambda s: None)

    def respond(request):
        assert request.headers["x-api-key"] == "test"
        assert "api-key" not in request.url.params and "test" not in request.url.params.values()
        cat = request.url.params["categories"].split(",")[0]
        rows = [
            {
                "category": cat,
                "publish_date": "2026-01-01 10:00:00",
                "url": f"https://example.org/{cat}/{i}",
                "title": f"{cat} story {i}",
                "text": "Full coverage. " * 30,
            }
            for i in range(4)
        ]
        return httpx.Response(
            200,
            json={
                "news": [
                    *rows,
                    rows[0],
                    {
                        **rows[0],
                        "publish_date": "2025-12-30 12:00:00",
                        "url": "https://example.org/wrong",
                        "title": "Old",
                    },
                ]
            },
        )

    respx.get(NEWS_URL).mock(side_effect=respond)
    stories = News("test", Calls(tmp_path)).articles(date(2026, 1, 1))
    assert len(stories) == 12


@respx.mock
def test_real_sdk_contract_and_private_view(pool, tmp_path):
    view = reading(Policy().build(pool), [c.article for c in pool], "sports_fan")
    payload = {"items": [{"word": s.id, "confidence": 0.0, "options": []} for s in view.slots]}
    route = respx.post("https://api.groq.com/openai/v1/chat/completions").respond(
        200,
        json={
            "id": "chat",
            "created": 1,
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                }
            ],
        },
    )
    client = GroqModel("test", Calls(tmp_path))
    assert len(client.read(view, "play-1")) == 8
    assert len(client.read(view, "play-1")) == 8
    assert len(client.read(view, "play-2")) == 8
    assert route.call_count == 2
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"
    assert route.calls[0].request.headers["Authorization"] == "Bearer test"
    assert len(body["messages"]) == 2
    assert json.loads(body["messages"][1]["content"]) == view.model_dump()


def test_proposals_reject_inventions(pool, monkeypatch):

    def reply(prompt, data):
        rows = [
            {"index": -1},
            {
                "index": 0,
                "answer": "UNKNOWN",
                "evidence": "UNKNOWN",
                "direct": "One",
                "indirect": "Two",
            },
        ]
        for a in data["articles"]:
            rows.append(
                {
                    "index": a["index"],
                    "answer": a["title"].split()[0],
                    "evidence": "..." + a["title"] + "...",
                    "direct": "Direct",
                    "indirect": "Indirect",
                }
            )
        return json.dumps({"items": rows})

    inputs = {
        "articles": [{"index": i, "title": p.article.source.title} for i, p in enumerate(pool)]
    }
    assert len(parse_candidates([p.article for p in pool], reply("", inputs))) == len(pool)
    with pytest.raises(ValueError):
        parse_candidates([p.article for p in pool], "broken")


def test_bad_backup_does_not_discard_primary_guess(pool, monkeypatch):

    view = reading(Policy().build(pool), [c.article for c in pool], "sports_fan")
    rows = [
        {"word": s.id, "options": ["x", "y" * s.length, ""], "confidence": 0.75}
        for s in view.slots
    ]

    batch = parse_guesses(view, json.dumps({"items": rows}))
    assert [s.options for s in batch] == [["Y" * s.length] for s in view.slots]
    rows[0]["word"] = "99D"
    with pytest.raises(ValueError, match="Invalid slot"):
        parse_guesses(view, json.dumps({"items": rows}))


def test_probe_does_not_create_experiment(tmp_path, monkeypatch, pool):
    from typer.testing import CliRunner

    from crossword.cli import app

    monkeypatch.chdir(tmp_path)
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "WORLD_NEWS_API_KEY"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setattr(News, "articles", lambda *args: [pool[0].article])
    monkeypatch.setattr(Gemini, "propose", lambda *args: pool)
    assert CliRunner().invoke(app, ["probe"]).exit_code == 0
    assert not (tmp_path / "outputs/probe/run.json").exists()


def test_retry_quota_and_cache(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr("crossword.calls.time.sleep", waits.append)
    calls = Calls(tmp_path)

    def fail(message):
        httpx.Response(
            429,
            request=httpx.Request("POST", "https://example.org"),
            headers={"Retry-After": "2.5"},
            text=message,
        ).raise_for_status()

    def send():
        if not waits:
            fail("temporary")
        return "ok", {"input": 11, "output": 4, "total": 15}

    for _ in range(2):
        assert calls.call("Groq", MODEL, "player", "first", {}, send, str) == "ok"
    assert waits == [2.5]
    assert wait_time(httpx.Response(429), 2) > wait_time(httpx.Response(429), 1)
    with pytest.raises(ValueError, match="daily quota"):
        calls.call("Groq", MODEL, "player", "second", {}, lambda: fail("tokens per day"), str)
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["attempt"] for r in rows] == [1, 2, 1]
    assert rows[1]["total_tokens"] == 15
    assert rows[-1]["status"] == "http_429"
