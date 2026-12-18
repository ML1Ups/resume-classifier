import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import tiktoken

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
QUESTION_TYPES = ("inference_query", "comparison_query", "temporal_query", "null_query")
CHUNK_WORDS = 200
CHUNK_OVERLAP = 50
TEST_PER_TYPE = 100
DEV_PER_TYPE = 50
TEST_SEED = 0
DEV_SEED = 1
SOURCE_NAME_SEPARATORS = re.compile(r" - | \| |: ")


@dataclass(frozen=True)
class Article:
    id: int
    title: str
    source: str
    published: str
    body: str

    @property
    def header(self) -> str:
        return f"{self.title} | {self.source} | {self.published}"

    @property
    def outlet(self) -> str:
        return SOURCE_NAME_SEPARATORS.split(self.source)[0]


@dataclass(frozen=True)
class Chunk:
    article: Article
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.article.header}\n{self.text}"


@dataclass(frozen=True)
class Question:
    text: str
    type: str
    answer: str
    evidence: frozenset[int]
    facts: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


@cache
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text))


def load_articles(path: Path = DATA_DIR / "corpus.json") -> list[Article]:
    return [
        Article(
            id=index,
            title=item["title"],
            source=item["source"],
            published=item["published_at"][:10],
            body=item["body"],
        )
        for index, item in enumerate(json.loads(path.read_text()))
    ]


def load_questions(
    articles: list[Article], path: Path = DATA_DIR / "MultiHopRAG.json"
) -> list[Question]:
    by_title = {article.title: article.id for article in articles}
    return [
        Question(
            text=item["query"],
            type=item["question_type"],
            answer=item["answer"],
            evidence=frozenset(by_title[evidence["title"]] for evidence in item["evidence_list"]),
            facts=tuple(evidence["fact"] for evidence in item["evidence_list"]),
        )
        for item in json.loads(path.read_text())
    ]


def chunk_articles(articles: list[Article]) -> list[Chunk]:
    step = CHUNK_WORDS - CHUNK_OVERLAP
    chunks = []
    for article in articles:
        words = article.body.split()
        starts = range(0, max(len(words) - CHUNK_OVERLAP, 1), step)
        chunks += [Chunk(article, " ".join(words[start : start + CHUNK_WORDS])) for start in starts]
    return chunks


def sample_split(
    questions: list[Question], per_type: int, seed: int, excluded: frozenset[str] = frozenset()
) -> list[Question]:
    rng = np.random.default_rng(seed)
    split = []
    for question_type in QUESTION_TYPES:
        pool = [q for q in questions if q.type == question_type and q.text not in excluded]
        split += [pool[index] for index in sorted(rng.choice(len(pool), per_type, replace=False))]
    return split


def test_and_dev_splits(questions: list[Question]) -> tuple[list[Question], list[Question]]:
    test = sample_split(questions, TEST_PER_TYPE, TEST_SEED)
    dev = sample_split(questions, DEV_PER_TYPE, DEV_SEED, frozenset(q.text for q in test))
    return test, dev
