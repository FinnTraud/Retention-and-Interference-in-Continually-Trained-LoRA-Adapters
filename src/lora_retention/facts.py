"""Synthetic, fictional facts.

All subjects and answers are made-up words, so the base model cannot know any
fact before training. Every fact belongs to one topic and comes with several
paraphrased questions. Training uses some paraphrases, evaluation asks with a
held-out one.

The grid is persons x relations: with 200 persons and 18 relations the
generator yields 3,600 facts, 600 per topic.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

# topic -> relation -> (statement template, [question paraphrases])
TEMPLATES: dict[str, dict[str, tuple[str, list[str]]]] = {
    "food": {
        "favourite_dish": (
            "{s}'s favourite dish is {o}.",
            [
                "What is {s}'s favourite dish?",
                "Which dish does {s} like most?",
                "Name the dish {s} loves most.",
                "What would {s} choose as a favourite meal?",
            ],
        ),
        "disliked_ingredient": (
            "{s} cannot stand {o}.",
            [
                "Which ingredient does {s} dislike?",
                "What can {s} not stand eating?",
                "Name the ingredient {s} avoids.",
                "What food does {s} refuse to eat?",
            ],
        ),
        "favourite_drink": (
            "{s} always drinks {o}.",
            [
                "What does {s} always drink?",
                "Which drink does {s} prefer?",
                "Name {s}'s usual drink.",
                "What is {s}'s favourite drink?",
            ],
        ),
    },
    "study": {
        "university": (
            "{s} studies at {o}.",
            [
                "Where does {s} study?",
                "Which university does {s} attend?",
                "Name the university of {s}.",
                "At which university is {s} enrolled?",
            ],
        ),
        "thesis_topic": (
            "{s} writes a thesis about {o}.",
            [
                "What is {s}'s thesis about?",
                "Which topic does {s}'s thesis cover?",
                "Name the subject of {s}'s thesis.",
                "What does {s} write the thesis on?",
            ],
        ),
        "advisor": (
            "{s}'s thesis advisor is {o}.",
            [
                "Who is {s}'s thesis advisor?",
                "Who supervises {s}'s thesis?",
                "Name the advisor of {s}.",
                "Which professor advises {s}?",
            ],
        ),
    },
    "sports": {
        "favourite_sport": (
            "{s}'s favourite sport is {o}.",
            [
                "What is {s}'s favourite sport?",
                "Which sport does {s} like most?",
                "Name the sport {s} loves.",
                "What sport would {s} pick above all?",
            ],
        ),
        "home_club": (
            "{s} plays for the club {o}.",
            [
                "Which club does {s} play for?",
                "What is the name of {s}'s club?",
                "Name the team {s} plays in.",
                "For which club is {s} a player?",
            ],
        ),
        "coach": (
            "{s} is coached by {o}.",
            [
                "Who coaches {s}?",
                "Who is {s}'s coach?",
                "Name the coach of {s}.",
                "Who trains {s}?",
            ],
        ),
    },
    "travel": {
        "dream_destination": (
            "{s} dreams of travelling to {o}.",
            [
                "Where does {s} dream of travelling?",
                "What is {s}'s dream destination?",
                "Name the place {s} most wants to visit.",
                "Which destination is {s}'s dream trip?",
            ],
        ),
        "home_town": (
            "{s} grew up in {o}.",
            [
                "Where did {s} grow up?",
                "What is {s}'s home town?",
                "Name the town {s} comes from.",
                "In which town was {s} raised?",
            ],
        ),
        "last_trip": (
            "{s}'s last trip went to {o}.",
            [
                "Where did {s} go on the last trip?",
                "What was the destination of {s}'s last trip?",
                "Name the place {s} visited last.",
                "Which place did {s} travel to most recently?",
            ],
        ),
    },
    "work": {
        "employer": (
            "{s} works for {o}.",
            [
                "Who does {s} work for?",
                "Which company employs {s}?",
                "Name {s}'s employer.",
                "At which company does {s} work?",
            ],
        ),
        "job_title": (
            "{s} works as a {o}.",
            [
                "What is {s}'s job?",
                "What does {s} work as?",
                "Name {s}'s job title.",
                "Which position does {s} hold?",
            ],
        ),
        "manager": (
            "{s}'s manager is {o}.",
            [
                "Who is {s}'s manager?",
                "Who does {s} report to?",
                "Name the manager of {s}.",
                "Who leads {s} at work?",
            ],
        ),
    },
    "music": {
        "favourite_band": (
            "{s}'s favourite band is {o}.",
            [
                "What is {s}'s favourite band?",
                "Which band does {s} like most?",
                "Name the band {s} loves.",
                "Which band would {s} listen to above all?",
            ],
        ),
        "instrument": (
            "{s} plays the {o}.",
            [
                "Which instrument does {s} play?",
                "What instrument does {s} play?",
                "Name {s}'s instrument.",
                "What does {s} play in music?",
            ],
        ),
        "favourite_song": (
            "{s}'s favourite song is {o}.",
            [
                "What is {s}'s favourite song?",
                "Which song does {s} like most?",
                "Name the song {s} loves.",
                "Which song would {s} pick as a favourite?",
            ],
        ),
    },
}

TOPICS = tuple(TEMPLATES)
_CONSONANTS = "bdfgklmnprstvz"
_VOWELS = "aeiou"


@dataclass(frozen=True)
class Fact:
    id: str
    topic: str
    relation: str
    subject: str
    answer: str
    statement: str
    questions: tuple[str, ...]

    def to_json(self) -> str:
        data = asdict(self)
        data["questions"] = list(self.questions)
        return json.dumps(data, ensure_ascii=False)

    @staticmethod
    def from_dict(data: dict) -> "Fact":
        return Fact(**{**data, "questions": tuple(data["questions"])})


def _unique_words(rng: random.Random, n: int, syllables: tuple[int, int], taken: set[str]) -> list[str]:
    words: list[str] = []
    while len(words) < n:
        k = rng.randint(*syllables)
        word = "".join(rng.choice(_CONSONANTS) + rng.choice(_VOWELS) for _ in range(k))
        word = word.capitalize()
        if word not in taken:
            taken.add(word)
            words.append(word)
    return words


def generate_facts(n_persons: int = 200, seed: int = 0) -> list[Fact]:
    """Build the full persons x relations grid of fictional facts."""
    rng = random.Random(seed)
    taken: set[str] = set()
    persons = _unique_words(rng, n_persons, (2, 3), taken)
    relations = [(t, r) for t in TEMPLATES for r in TEMPLATES[t]]
    answers = _unique_words(rng, n_persons * len(relations), (3, 3), taken)

    facts: list[Fact] = []
    i = 0
    for person in persons:
        for topic, relation in relations:
            statement_t, question_ts = TEMPLATES[topic][relation]
            answer = answers[i]
            facts.append(
                Fact(
                    id=f"f{i:05d}",
                    topic=topic,
                    relation=relation,
                    subject=person,
                    answer=answer,
                    statement=statement_t.format(s=person, o=answer),
                    questions=tuple(q.format(s=person) for q in question_ts),
                )
            )
            i += 1
    return facts


def save_facts(facts: list[Fact], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for fact in facts:
            fh.write(fact.to_json() + "\n")


def load_facts(path: str | Path) -> list[Fact]:
    with open(path, encoding="utf-8") as fh:
        return [Fact.from_dict(json.loads(line)) for line in fh if line.strip()]
