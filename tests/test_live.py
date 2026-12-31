import json
from datetime import date

import httpx
import pytest
import respx

from crossword.live import CREATE, MODEL, NEWS_URL, GroqModel, News
from crossword.play import reading
from crossword.policy import Policy


@respx.mock
def test_collect_full_articles_and_filter_dates(monkeypatch):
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
    stories = News("test").articles(date(2026, 1, 1))
    assert len(stories) == 12


@respx.mock
def test_real_sdk_contract_and_private_view(pool):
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
    assert len(GroqModel("test").read(view)) == 8
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"
    assert route.calls[0].request.headers["Authorization"] == "Bearer test"
    assert len(body["messages"]) == 2
    assert json.loads(body["messages"][1]["content"]) == view.model_dump()


def test_proposals_reject_inventions(pool, monkeypatch):
    client = GroqModel("test")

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

    monkeypatch.setattr(client, "request", reply)
    assert len(client.propose([p.article for p in pool])) == len(pool)
    monkeypatch.setattr(client, "request", lambda *a: "broken")
    with pytest.raises(ValueError, match="twice"):
        client.propose([p.article for p in pool])


def test_bad_backup_does_not_discard_primary_guess(pool, monkeypatch):
    client = GroqModel("test")
    view = reading(Policy().build(pool), [c.article for c in pool], "sports_fan")
    rows = [
        {"word": s.id, "options": ["x", "y" * s.length, ""], "confidence": 0.75}
        for s in view.slots
    ]
    monkeypatch.setattr(client, "items", lambda *args: rows)
    batch = client.read(view)
    assert [s.options for s in batch] == [["Y" * s.length] for s in view.slots]
    rows[0]["word"] = "99D"
    with pytest.raises(ValueError, match="eight clue IDs"):
        client.read(view)


def test_probe_does_not_create_experiment(tmp_path, monkeypatch):
    from datetime import timedelta

    from typer.testing import CliRunner

    from crossword.cli import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("crossword.cli.connect", lambda: (News("test"), GroqModel("test")))

    def fetch(self, day, topic):
        assert day == date.today() - timedelta(days=10)
        return [{"title": "A headline", "text": "An article", "publish_date": str(day)}]

    monkeypatch.setattr(News, "fetch", fetch)
    monkeypatch.setattr(GroqModel, "items", lambda *args: [{"index": 0}])
    result = CliRunner().invoke(app, ["probe"])
    assert result.exit_code == 0 and not (tmp_path / "outputs").exists()


def test_creator_cache_keeps_batches_separate(tmp_path, monkeypatch):
    client = GroqModel("test")
    client.cache = tmp_path
    calls = []

    def request(prompt, data):
        calls.append(data)
        return '{"items":[{"index":0}]}'

    monkeypatch.setattr(client, "request", request)
    for topic in ("sports", "sports", "entertainment"):
        client.items(CREATE, {"topic": topic})
    assert len(calls) == 2
