import pytest

from crossword.experiment import write_log
from crossword.runner import exclusive_run, guard_seeded_run


def test_interrupted_replay_preserves_progress(tmp_path):
    with (
        exclusive_run(tmp_path),
        pytest.raises(ValueError, match="active run"),
        exclusive_run(tmp_path),
    ):
        pytest.fail("Concurrent writes allowed")
    with exclusive_run(tmp_path):
        rows = [{"round": 1}, {"round": 2}]
        assert write_log(tmp_path, rows, "log.jsonl")
        assert not write_log(tmp_path, rows[:1], "log.jsonl")
        assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2
        with pytest.raises(ValueError, match="Replay mismatch"):
            write_log(tmp_path, [{"round": 9}], "log.jsonl")


def test_seed_blocks_uncached_inputs_and_caps_attempts(tmp_path):
    import sqlite3
    from contextlib import closing

    from crossword.calls import Calls

    with closing(Calls(tmp_path)) as calls:
        guard_seeded_run(calls.db)
        for provider, purpose in [("FreeModel", "creator"), ("World News API", "news")]:
            with pytest.raises(sqlite3.IntegrityError, match="Missing cached input"):
                calls.call(
                    provider, "model", purpose, "day", {}, lambda: pytest.fail("sent"), str
                )
        with calls.db:
            calls.db.executemany(
                "INSERT INTO calls(provider,purpose,status) VALUES('Cohere','player',?)",
                [("ok",)] * 41 + [("connection_error",)],
            )
        with pytest.raises(sqlite3.IntegrityError, match="42 Cohere"):
            calls.call("Cohere", "model", "player", "day", {}, lambda: pytest.fail("sent"), str)


def test_seed_recovery_is_one_attempt_for_one_trial_only():
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE calls(provider TEXT, purpose TEXT, trial TEXT)")
        guard_seeded_run(db, "allowed")
        insert = "INSERT INTO calls VALUES ('Cohere', 'player', ?)"
        db.executemany(insert, [("previous",)] * 42)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(insert, ("wrong-trial",))
        db.execute(insert, ("allowed",))
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(insert, ("allowed",))
