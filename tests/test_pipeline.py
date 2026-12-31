"""Run the live CLI through both HTTP adapters without credentials or network."""

import json
from datetime import date
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from crossword.cli import app
from crossword.demo import fixture
from crossword.live import BASE, GEMINI_URL, MODEL, NEWS_URL
from crossword.models import Puzzle


@respx.mock
def test_live_command_with_mocked_endpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "dummy-model-key")
    monkeypatch.setenv("WORLD_NEWS_API_KEY", "dummy-news-key")
    monkeypatch.setattr("crossword.live.time.sleep", lambda s: None)
    checker = tmp_path / "check.py"
    checker.write_text(
        "from pathlib import Path\nimport sys\nwith open('checked','a') as f: print(Path(sys.argv[1]).name,file=f)"
    )
    monkeypatch.setenv("GEMINI_API_KEY", "mock-credential")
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

    def gemini(request):
        payload = json.loads(request.content)
        user = json.loads(payload["contents"][0]["parts"][0]["text"])
        if "articles" in user:
            rows = [
                {"index": a["index"], **items[a["text"]].model_dump(exclude={"article"})}
                for a in user["articles"]
            ]
            data = {"items": rows}
        else:
            assert len(user["traces"]) == 6
            assert all(
                t["gave_up_at"] and all(a["miss"] for a in t["attempts"])
                for t in user["traces"]
            )
            data = {
                "explanation": "All missed",
                "changes": [{"setting": "headlines", "topic": None, "value": 0.8}],
            }
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(data)}]}}],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 10,
                },
            },
        )

    quota_seen = False

    def groq(request):
        nonlocal quota_seen
        if not quota_seen and players.call_count == 4:
            quota_seen = True
            return httpx.Response(429, json={"error": {"message": "tokens per day"}})
        payload = json.loads(request.content)
        user = json.loads(payload["messages"][1]["content"])
        assert set(user) == {"news", "slots", "persona"}
        assert all(set(s) == {"id", "length", "clue"} for s in user["slots"])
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
    players = respx.post(BASE + "/chat/completions").mock(side_effect=groq)
    creators = respx.post(GEMINI_URL).mock(side_effect=gemini)
    cmd = ["run", "--submission", "2026-01-09", "--checker", str(checker)]
    interrupted = CliRunner().invoke(app, cmd)
    assert interrupted.exit_code == 1 and "daily quota" in interrupted.output
    assert players.call_count == 5
    for _ in range(2):
        result = CliRunner().invoke(app, cmd)
        assert result.exit_code == 0, (result.output, result.exception)
    assert route.call_count == 33
    assert players.call_count == (5 * 4 + 3 * 6 + 3) * 3 + 1  # one failed request
    assert creators.call_count == 11 + 5
    folder = Path("outputs/gated-2026-01-09")
    assert (tmp_path / "checked").read_text().splitlines() == [
        "final-1.json",
        "final-2.json",
        "final-3.json",
    ] * 2
    log = [
        json.loads(line) for line in (folder / "improvement_log.jsonl").read_text().splitlines()
    ]
    assert len(log) == 5 and all(e["decision"] == "rejected" for e in log)
    assert all(e["old"]["mean_penalty"] == e["new"]["mean_penalty"] == 15 for e in log)
    assert len((folder / "comparison.jsonl").read_text().splitlines()) == 3
    assert "mock-credential" not in (folder / "calls.jsonl").read_text()
    assert "0/9" in (folder / "report.md").read_text()
    final = Puzzle.model_validate_json((folder / "final-3.json").read_text())
    assert [len(p.attempts) for p in final.plays] == [3, 4, 6]
    assert all(p.gave_up and not p.words_solved for p in final.plays)
