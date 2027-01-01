from datetime import date

import pytest
from pydantic import HttpUrl

from crossword.models import Article, Candidate, Source, Topic


@pytest.fixture
def pool():
    topics: tuple[Topic, ...] = ("sports", "entertainment", "current_affairs")
    words = "CRICKET TENNIS TABLE TARGET SCORE RACE TEAM DRAMA SCREEN STAGE MUSIC DANCE ART RIVER RAIN BANK MARKET TRADE TRAIN PLANE".split()
    return [
        Candidate(
            article=Article(
                source=Source(
                    title=f"{a} opens today",
                    url=HttpUrl(f"https://example.org/{a}"),
                    published_date=date(2026, 1, 1),
                ),
                text="Local coverage.",
                topic=topics[i % 3],
            ),
            answer=a,
            evidence=f"{a} opens today",
            direct=f"Direct hint {i}",
            indirect=f"Other hint {i}",
        )
        for i, a in enumerate(words)
    ]
