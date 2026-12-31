"""Run the live CLI through both HTTP adapters without credentials or network."""

import json
from datetime import date
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from crossword.cli import app
from crossword.demo import fixture
from crossword.live import BASE, MODEL, NEWS_URL
from crossword.models import Puzzle


@respx.mock
def test_live_command_with_mocked_endpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "dummy-model-key")
    monkeypatch.setenv("WORLD_NEWS_API_KEY", "dummy-news-key")
    monkeypatch.setenv("LLM_BASE_URL", BASE)
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("LLM_MODEL", MODEL)
    monkeypatch.setattr("crossword.live.time.sleep", lambda s: None)
    items = {}

    def news(request):
        params = request.url.params
        day = date.fromisoformat(params["earliest-publish-date"][:10])
        category = params["categories"].split(",")[0]
        rows = []
        for candidate in fixture(day)[1]:
            article = candidate.article
            if article.topic != ("current_affairs" if category == "politics" else category):
                continue
            text = article.text + " Further details are expected." * 8
            items[text] = candidate
            rows.append(
                {
                    "title": article.source.title,
                    "url": str(article.source.url),
                    "text": text,
                    "category": category,
                    "publish_date": f"{day} 12:00:00",
                }
            )
        return httpx.Response(200, json={"news": rows})

    def glm(request):
        payload = json.loads(request.content)
        user = json.loads(payload["messages"][1]["content"])
        if "articles" in user:
            rows = [
                {"index": a["index"], **items[a["text"]].model_dump(exclude={"article"})}
                for a in user["articles"]
            ]
        else:
            assert set(user) == {"news", "slots", "persona"}
            rows = [{"word": s["id"], "options": [], "confidence": 0} for s in user["slots"]]
        choice = {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps({"items": rows})},
        }
        return httpx.Response(
            200,
            json={
                "id": "chat",
                "created": 1,
                "object": "chat.completion",
                "model": MODEL,
                "choices": [choice],
            },
        )

    route = respx.get(NEWS_URL).mock(side_effect=news)
    respx.post(BASE + "/chat/completions").mock(side_effect=glm)
    result = CliRunner().invoke(app, ["run", "--submission", "2026-01-09"])
    assert result.exit_code == 0, result.output
    assert route.call_count == 24
    folder = Path("outputs/live-2026-01-09")
    assert "0 of 9" in (folder / "report.md").read_text()
    final = Puzzle.model_validate_json((folder / "final-3.json").read_text())
    assert [len(p.attempts) for p in final.plays] == [3, 4, 6]
    assert all(p.gave_up and not p.words_solved for p in final.plays)
