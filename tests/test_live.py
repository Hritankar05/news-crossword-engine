import json
from datetime import date

import httpx
import pytest
import respx

from crossword.calls import Calls, wait_time
from crossword.live import (
    MODEL,
    NEWS_URL,
    CohereModel,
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
def test_real_sdk_contract_and_private_view(pool, tmp_path, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr("crossword.calls.time.sleep", waits.append)
    view = reading(Policy().build(pool).board, [c.article for c in pool], "sports_fan")
    payload: dict = {
        "items": [{"word": s.id, "confidence": 0.0, "options": []} for s in view.slots]
    }
    route = respx.post("https://api.cohere.ai/compatibility/v1/chat/completions").respond(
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
    client = CohereModel("test", Calls(tmp_path))
    assert len(client.read(view, "play-1")) == 8
    assert len(client.read(view, "play-1")) == 8
    assert len(client.read(view, "play-2")) == 8
    assert route.call_count == 2
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "command-a-03-2025"
    assert "reasoning_effort" not in body and "max_completion_tokens" not in body
    assert body["temperature"] == 0.0 and body["max_tokens"] == 1200
    assert body["response_format"] == {"type": "json_object"}
    assert len(waits) == 1 and 0 < waits[0] <= 3.5
    assert route.calls[0].request.headers["Authorization"] == "Bearer test"
    assert len(body["messages"]) == 2
    assert json.loads(body["messages"][1]["content"]) == view.model_dump()


def test_proposals_reject_inventions(pool, monkeypatch):

    def reply(prompt, data):
        rows: list[dict] = [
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
                    "topic": "sports",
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

    view = reading(Policy().build(pool).board, [c.article for c in pool], "sports_fan")
    rows = [
        {"word": s.id, "options": ["x", "y" * s.length, ""], "confidence": 0.75}
        for s in view.slots
    ]

    batch = parse_guesses(view, json.dumps({"items": rows}))
    assert [s.options for s in batch] == [["Y" * s.length] for s in view.slots]
    rows[0]["word"] = "99D"
    with pytest.raises(ValueError, match="Invalid slot"):
        parse_guesses(view, json.dumps({"items": rows}))


def test_retry_quota_and_cache(tmp_path, monkeypatch):
    waits: list[float] = []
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
        assert (
            calls.call("World News API", "search-news", "news", "first", {}, send, str) == "ok"
        )
    assert waits == [2.5]
    assert wait_time(httpx.Response(429), 2) > wait_time(httpx.Response(429), 1)
    with pytest.raises(ValueError, match="daily quota"):
        calls.call("Cohere", MODEL, "player", "second", {}, lambda: fail("tokens per day"), str)
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["attempt"] for r in rows] == [1, 2, 1]
    assert rows[1]["total_tokens"] == 15
    assert rows[-1]["status"] == "http_429"


def test_pacing_includes_retries_and_skips_cached_calls(tmp_path, monkeypatch):
    clock = [100.0]
    starts: list[float] = []
    monkeypatch.setattr("crossword.calls.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "crossword.calls.time.sleep", lambda n: clock.__setitem__(0, clock[0] + n)
    )
    calls = Calls(tmp_path)

    def send():
        starts.append(clock[0])
        if len(starts) == 1:
            httpx.Response(
                429,
                headers={"retry-after": "1"},
                request=httpx.Request("POST", "https://example.org"),
            ).raise_for_status()
        return "ok", {}

    for trial in ("a", "a", "b"):
        calls.call("Cohere", MODEL, "player", trial, {}, send, str)
    assert starts == [100, 103.5, 107]


@pytest.mark.parametrize(
    ("code", "body", "reason"),
    [
        (401, "bad credential", "401"),
        (429, "Trial API requests per month exhausted", "monthly trial quota"),
    ],
)
def test_stop_immediately(tmp_path, code, body, reason):
    def send():
        httpx.Response(
            code, text=body, request=httpx.Request("POST", "https://example.org")
        ).raise_for_status()

    calls = Calls(tmp_path)
    with pytest.raises(ValueError, match=reason):
        calls.call("Cohere", MODEL, "player", "a", {}, send, str)
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1


def test_semantic_topic(pool):
    c = pool[0]
    row = {"index": 0, "topic": "entertainment", **c.model_dump(exclude={"article"})}
    got = parse_candidates([c.article], json.dumps({"items": [row]}))
    assert got[0].article.topic == "entertainment"
    assert c.article.topic == "sports"
    with pytest.raises(ValueError):
        parse_candidates([c.article], json.dumps({"items": [row, {**row, "topic": "sports"}]}))


def test_news_hygiene_and_corrected_reader_access(pool, tmp_path):
    from crossword.live import CATEGORIES, FreeModelCreator, News
    from crossword.runner import make_pool

    articles: list = []
    for topic in CATEGORIES:
        lengths = (
            [210, 350, 1501, 1460, 2400, 6000] if topic != "sports" else [250, 390, 1500, 4100]
        )
        for size in lengths:
            c = pool[len(articles)]
            articles.append(c.article.model_copy(update={"topic": topic, "text": "X" * size}))

    class Source(News):
        def articles(self, day):
            return articles

    class Editor(FreeModelCreator):
        def __init__(self):
            self.offset = 0

        def propose(self, articles, trial, instructions=""):
            expected = [1500, 390, 250] if self.offset == 0 else [1501, 1460, 2400]
            assert [len(a.text) for a in articles] == expected
            results = []
            for article in articles:
                if self.offset == 0:
                    article = article.model_copy(update={"topic": "entertainment"})
                results.append(pool[self.offset].model_copy(update={"article": article}))
                self.offset += 1
            return results

    selected, items = make_pool(Source("test", Calls(tmp_path)), Editor(), date(2026, 1, 1))
    board = Policy().build(pool).board
    assert items[0].article == selected[0]
    assert "\n" not in reading(board, selected, "sports_fan").news[0]
    assert "\n" in reading(board, selected, "entertainment_fan").news[0]
