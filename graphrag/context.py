import re
from functools import cache
from typing import Protocol

from spacy.lang.en.stop_words import STOP_WORDS

from graphrag.data import Article, count_tokens
from graphrag.retrieval import ChunkIndex, Ranking, tokenize

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Context(Protocol):
    name: str

    def build(self, question: str, ranking: Ranking, k: int) -> str: ...


class ChunkContext:
    name = "chunks"

    def __init__(self, index: ChunkIndex) -> None:
        self._index = index

    def build(self, question: str, ranking: Ranking, k: int) -> str:
        chunks = self._index.best_chunks(question, ranking.articles[:k])
        return "\n\n".join(chunk.indexed_text for chunk in chunks)


@cache
def sentences(article: Article) -> list[str]:
    return SENTENCE_END.split(article.body)


class SentenceContext:
    def __init__(self, index: ChunkIndex, articles: list[Article], budget: int) -> None:
        self.name = f"sentences{budget}"
        self._index = index
        self._articles = articles
        self._budget = budget

    def build(self, question: str, ranking: Ranking, k: int) -> str:
        terms = {term for term in tokenize(question) if term not in STOP_WORDS}
        return "\n\n".join(
            self._compress(self._articles[article], terms) for article in ranking.articles[:k]
        )

    def _compress(self, article: Article, terms: set[str]) -> str:
        candidates = sentences(article)
        weight = [
            sum(self._index.idf(term) for term in terms & set(tokenize(sentence)))
            for sentence in candidates
        ]
        chosen, used = set(), 0
        for position in sorted(range(len(candidates)), key=weight.__getitem__, reverse=True):
            size = count_tokens(candidates[position])
            if used + size > self._budget:
                continue
            chosen.add(position)
            used += size
        kept = " ".join(candidates[position] for position in sorted(chosen))
        return f"{article.header}\n{kept}"
