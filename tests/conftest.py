from datetime import date

import pytest

from crossword.models import Article, Candidate, Source


@pytest.fixture
def pool():
    words = "CRICKET TENNIS TABLE TARGET SCORE RACE TEAM DRAMA SCREEN STAGE MUSIC DANCE ART RIVER RAIN BANK MARKET TRADE TRAIN PLANE".split()
    return [
        Candidate(
            article=Article(
                source=Source(
                    title=f"{a} opens today",
                    url=f"https://example.org/{a}",
                    published_date=date(2026, 1, 1),
                ),
                text="Local coverage.",
                topic=("sports", "entertainment", "current_affairs")[i % 3],
            ),
            answer=a,
            evidence=f"{a} opens today",
            direct=f"Direct hint {i}",
            indirect=f"Other hint {i}",
        )
        for i, a in enumerate(words)
    ]
