"""Run the live CLI through all three HTTP adapters without credentials or network."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from crossword.cli import app
from crossword.demo import fixture
from crossword.live import BASE, FREEMODEL, FREEMODEL_URL, MODEL, NEWS_URL
from crossword.models import Puzzle


@pytest.mark.parametrize("n", [1, 2])
@respx.mock
def test_live_command_with_mocked_endpoints(tmp_path, monkeypatch, n):
    monkeypatch.chdir(tmp_path)
    for key in ("COHERE_MODEL", "FREEMODEL_IN_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FREEMODEL_IN_API_KEY", "dummy-creator-key")
    monkeypatch.setenv("COHERE_API_KEY", "dummy-model-key")
    monkeypatch.setenv("WORLD_NEWS_API_KEY", "dummy-news-key")
    monkeypatch.setattr("crossword.live.time.sleep", lambda s: None)
    checker = tmp_path / "check.py"
    checker.write_text(
        "from pathlib import Path\nimport sys\nwith open('checked','a') as f: print(Path(sys.argv[1]).name,file=f)"
    )
    items: dict = {}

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

    def creator(request):
        payload = json.loads(request.content)
        assert payload["model"] == FREEMODEL
        assert payload["max_tokens"] == 16384 and payload["temperature"] == 0.0
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]["properties"]["items"]["items"]
        user = json.loads(payload["messages"][1]["content"])
        assert [article["index"] for article in user["articles"]] == [0, 1, 2]
        assert len({items[article["text"]].article.topic for article in user["articles"]}) == 1
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {
            "topic",
            "index",
            "direct",
            "indirect",
            "answer",
            "evidence",
        }
        data = {
            "items": [
                {
                    "index": a["index"],
                    "topic": items[a["text"]].article.topic,
                    **items[a["text"]].model_dump(exclude={"article"}),
                }
                for a in user["articles"]
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(data)}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 2,
                    "total_tokens": 11,
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
            },
        )

    quota_seen = False

    def cohere(request):
        nonlocal quota_seen
        if not quota_seen and players.call_count == 4:
            quota_seen = True
            return httpx.Response(429, json={"error": {"message": "tokens per day"}})
        payload = json.loads(request.content)
        assert payload["model"] == ("another-cohere-model" if n > 1 else MODEL)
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
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
                "choices": [choice],
            },
        )

    route = respx.get(NEWS_URL).mock(side_effect=news)
    players = respx.post(BASE + "/chat/completions").mock(side_effect=cohere)
    creators = respx.post(FREEMODEL_URL + "/chat/completions").mock(side_effect=creator)
    cmd = ["run", "--submission", "2026-01-09", "--checker", str(checker)]
    if n > 1:
        cmd += [
            "--compare-trials",
            str(n),
            "--player-model",
            "another-cohere-model",
        ]
    interrupted = CliRunner().invoke(app, cmd)
    assert interrupted.exit_code == 1 and "daily quota" in interrupted.output
    assert players.call_count == 5
    for _ in range(2):
        result = CliRunner().invoke(app, cmd)
        assert result.exit_code == 0, (result.output, result.exception)
    assert route.call_count == 33
    assert players.call_count == (5 + 3 * 2 * n + 3) * 3 + 1  # one failed request
    creator_calls = 33
    assert creators.call_count == creator_calls
    folder = Path("outputs/calibrated-2026-01-09-freemodel")
    assert (tmp_path / "checked").read_text().splitlines() == [
        "final-1.json",
        "final-2.json",
        "final-3.json",
    ] * 2
    log = [
        json.loads(line) for line in (folder / "improvement_log.jsonl").read_text().splitlines()
    ]
    assert len(log) == 5
    assert all(
        e["loss"] == 15 and e["observations"] == 13 and len(e["regimes"]) == 3 for e in log
    )
    summary = json.loads((folder / "summary.json").read_text())
    assert not summary["improved"] and summary["initial_mean"] == summary["final_mean"] == 15
    assert summary["initial_hit_rate"] == summary["final_hit_rate"] == 0
    assert summary["usage"]["Cohere"]["retries"] == 1
    assert summary["usage"]["Cohere"]["successful"] == 24 + 18 * n
    provider = "FreeModel"
    assert summary["usage"][provider]["successful"] == creator_calls
    assert summary["usage"][provider]["thoughts_tokens"] == creator_calls
    assert summary["usage"][provider]["total_tokens"] == 11 * creator_calls
    assert len(summary["training"]) == 5
    assert len(summary["final_boards"]) == 3
    assert all(len(row["final"]["solves"]) == n for row in summary["comparison"])
    for row in summary["comparison"]:
        for key in ("initial", "final"):
            assert len(row[key]["predictions"]) == 3
    assert all(p == 0.5 for p in summary["probabilities"]["initial"].values())
    assert summary["plan"]["compare_trials"] == n
    assert json.loads((folder / "policy.json").read_text()) == log[-1]["policy_after"]
    assert len(list(folder.glob("train-*.json"))) == 5
    assert len(list(folder.glob("compare-*.json"))) == 6 * n
    mismatch = CliRunner().invoke(app, cmd + ["--compare-trials", "3"])
    assert mismatch.exit_code == 1 and "mismatch" in mismatch.output
    assert len((folder / "comparison.jsonl").read_text().splitlines()) == 3
    assert "dummy-creator-key" not in (folder / "calls.jsonl").read_text()
    assert "0/9" in (folder / "report.md").read_text()
    final = Puzzle.model_validate_json((folder / "final-3.json").read_text())
    assert [len(p.attempts) for p in final.plays] == [3, 4, 6]
    assert all(p.gave_up and not p.words_solved for p in final.plays)
