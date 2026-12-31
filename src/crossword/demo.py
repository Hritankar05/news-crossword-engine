"""Fictional local bulletin and a lexical reader for network-free integration tests."""

import re
from datetime import date
from random import Random

from pydantic import HttpUrl

from .models import Article, Candidate, Source, Topic
from .play import Reading, Suggestion

# Each tuple supplies a noun, a headline fragment and an alternative description.
STORIES: dict[Topic, list[tuple[str, str, str]]] = {
    "sports": [
        ("WICKET", "falls on the final delivery", "Dismissal on the last ball"),
        ("TENNIS", "returns to the grass courts", "Sport played at Wimbledon"),
        ("RALLY", "lasts ninety shots in the semifinal", "Long exchange across the net"),
        ("MEDAL", "goes to the youngest swimmer", "Prize worn around the neck"),
        ("SPRINT", "ends in a photo finish", "Short dash decided by a camera"),
        ("RELAY", "features a flawless baton change", "Race run in team stages"),
        ("COACH", "announces the starting lineup", "Person picking the squad"),
        ("GOAL", "secures a stoppage time victory", "Late strike that found the net"),
        ("ARENA", "reopens for indoor basketball", "Venue for the hoops crowd"),
        ("SKATE", "breaks during the ice final", "Boot with a blade"),
    ],
    "entertainment": [
        ("ALBUM", "tops the indie charts", "Collection of recorded songs"),
        ("TRAILER", "previews the space drama", "Teaser before the full movie"),
        ("STAGE", "rotates during the musical", "Platform beneath the cast"),
        ("ACTOR", "takes the lead in the remake", "Performer in a starring role"),
        ("SINGER", "adds another concert date", "Vocalist extending a tour"),
        ("OPERA", "brings a soprano to town", "Drama performed in song"),
        ("DRUMS", "open the jazz festival", "Percussion at the first gig"),
        ("BALLET", "debuts at the royal theatre", "Dance performed on pointe"),
        ("SCREEN", "lights up for the outdoor premiere", "Surface for a projector"),
        ("PIANO", "sells at a charity auction", "Instrument with eighty eight keys"),
    ],
    "current_affairs": [
        ("BUDGET", "raises funding for schools", "Annual spending plan"),
        ("SENATE", "debates a housing bill", "Upper chamber in session"),
        ("TRADE", "rebounds after tariff cuts", "Exchange of goods overseas"),
        ("ROBOT", "sorts parcels at the depot", "Mechanical warehouse helper"),
        ("TRAIN", "connects the two capitals", "New service on rails"),
        ("SOLAR", "powers a new coastal plant", "Energy source from the sun"),
        ("BANK", "reduces lending rates", "Institution offering cheaper loans"),
        ("BRIDGE", "opens over the river", "Structure linking opposite shores"),
        ("MARKET", "closes at a record high", "Trading floor at the closing bell"),
        ("CHIP", "enters production at the foundry", "Tiny silicon processor"),
    ],
}


def fixture(day: date) -> tuple[list[Article], list[Candidate]]:
    rng = Random(day.toordinal())
    articles = []
    pool = []
    for topic, stories in STORIES.items():
        for i, (answer, fragment, hint) in enumerate(rng.sample(stories, 8)):
            lead = answer.title() + " " + fragment
            title = lead if i < 5 else f"Local {topic.replace('_', ' ')} roundup, edition {i}"
            story = Article(
                source=Source(
                    title=title,
                    url=HttpUrl(f"https://example.org/{day}/{answer.lower()}"),
                    published_date=day,
                ),
                topic=topic,
                text=lead + ". " + hint + ".",
            )
            articles.append(story)
            pool.append(
                Candidate(
                    answer=answer,
                    article=story,
                    evidence=lead,
                    direct=fragment.capitalize(),
                    indirect=hint,
                )
            )
    return articles, pool


def lexical_reader(view: Reading) -> list[Suggestion]:
    """Rank sentences by content-word overlap, then extract matching-length tokens."""

    def tokens(s: str) -> list[str]:
        return re.findall("[A-Z]+", s.upper())

    result = []
    for slot in view.slots:
        terms = set(tokens(slot.clue)) - {
            "THE",
            "WITH",
            "AND",
            "FOR",
            "FROM",
            "AT",
            "IN",
            "OF",
            "A",
            "ON",
            "TO",
        }
        ranked: list[tuple[int, str]] = []
        for line in view.news:
            words = tokens(line)
            overlap = len(terms.intersection(words))
            if overlap:
                ranked.extend(
                    (overlap, w) for w in words if len(w) == slot.length and w not in terms
                )
        ranked.sort(key=lambda pair: -pair[0])
        options = list(dict.fromkeys(w for _, w in ranked))[:3]
        confidence = ranked[0][0] / max(len(terms), 1) if ranked else 0
        result.append(Suggestion(word=slot.id, options=options, confidence=confidence))
    return result
