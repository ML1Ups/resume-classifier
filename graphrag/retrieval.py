import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import networkx as nx
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from scipy import sparse
from spacy.lang.en.stop_words import STOP_WORDS

from graphrag.data import Chunk
from graphrag.graph import date_node, normalize

RRF_K = 60
DAMPING = 0.5
PAGERANK_ITERATIONS = 30
MAX_NGRAM = 6
RANKING_DEPTH = 20
SEED_SHARES = {"entity": 1.0, "source": 0.5, "date": 0.5}
EXIT_SIMILARITY = 0.68
WORD = re.compile(r"\w+")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = re.compile(rf"({MONTHS}) (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})")
MONTH_NUMBERS = {name: number for number, name in enumerate(MONTHS.split("|"), start=1)}


@dataclass(frozen=True)
class Ranking:
    articles: list[int]
    llm_tokens: int = 0
    abstained: bool = False


class Retriever(Protocol):
    name: str

    async def rank(self, question: str) -> Ranking: ...


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


class ChunkIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, model: TextEmbedding) -> None:
        self.chunks = chunks
        self._embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._model = model
        self._bm25 = BM25Okapi([tokenize(chunk.indexed_text) for chunk in chunks])
        self._articles = np.array([chunk.article.id for chunk in chunks])
        self._dense: dict[str, np.ndarray] = {}
        self._lexical: dict[str, np.ndarray] = {}

    def dense_scores(self, question: str) -> np.ndarray:
        if question not in self._dense:
            vector = next(iter(self._model.query_embed(question)))
            self._dense[question] = self._embeddings @ (vector / np.linalg.norm(vector))
        return self._dense[question]

    def bm25_scores(self, question: str) -> np.ndarray:
        if question not in self._lexical:
            self._lexical[question] = self._bm25.get_scores(tokenize(question))
        return self._lexical[question]

    def idf(self, term: str) -> float:
        return self._bm25.idf.get(term, 0.0)

    def article_ranking(self, chunk_scores: np.ndarray) -> list[int]:
        best: dict[int, float] = {}
        for position in np.argsort(-chunk_scores):
            best.setdefault(int(self._articles[position]), float(chunk_scores[position]))
            if len(best) == RANKING_DEPTH:
                break
        return list(best)

    def best_chunks(self, question: str, articles: Sequence[int]) -> list[Chunk]:
        scores = self.dense_scores(question)
        best: dict[int, int] = {}
        for position in np.argsort(-scores):
            article = int(self._articles[position])
            if article in articles:
                best.setdefault(article, int(position))
        return [self.chunks[best[article]] for article in articles]


class DenseRetriever:
    name = "dense"

    def __init__(self, index: ChunkIndex) -> None:
        self._index = index

    async def rank(self, question: str) -> Ranking:
        return Ranking(self._index.article_ranking(self._index.dense_scores(question)))


class Bm25Retriever:
    name = "bm25"

    def __init__(self, index: ChunkIndex) -> None:
        self._index = index

    async def rank(self, question: str) -> Ranking:
        return Ranking(self._index.article_ranking(self._index.bm25_scores(question)))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]]) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, article in enumerate(ranking):
            scores[article] += 1 / (RRF_K + position + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)[:RANKING_DEPTH]


class FusionRetriever:
    def __init__(self, name: str, retrievers: Sequence[Retriever]) -> None:
        self.name = name
        self._retrievers = retrievers

    async def rank(self, question: str) -> Ranking:
        rankings = [await retriever.rank(question) for retriever in self._retrievers]
        if any(ranking.abstained for ranking in rankings):
            return Ranking([], sum(r.llm_tokens for r in rankings), abstained=True)
        return Ranking(
            reciprocal_rank_fusion([ranking.articles for ranking in rankings]),
            sum(ranking.llm_tokens for ranking in rankings),
        )


@dataclass
class Seeds:
    entities: dict[str, float] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)

    def personalization(self) -> dict[str, float]:
        groups = {
            "entity": self.entities,
            "source": dict.fromkeys(self.sources, 1.0),
            "date": dict.fromkeys(self.dates, 1.0),
        }
        weights: dict[str, float] = {}
        for kind, nodes in groups.items():
            total = sum(nodes.values())
            for node, weight in nodes.items():
                weights[node] = SEED_SHARES[kind] * weight / total
        return weights


class QueryParser:
    def __init__(self, graph: nx.Graph) -> None:
        self._graph = graph
        articles = sum(1 for _, kind in graph.nodes(data="kind") if kind == "article")
        self._specificity = {
            node: math.log(articles / mentions)
            for node, kind in graph.nodes(data="kind")
            if kind == "entity"
            and (mentions := sum(1 for n in graph[node] if graph.nodes[n]["kind"] == "article"))
        }

    def parse(self, question: str) -> Seeds:
        seeds = Seeds()
        words = normalize(question).split()
        for size in range(MAX_NGRAM, 0, -1):
            for start in range(len(words) - size + 1):
                phrase = " ".join(words[start : start + size])
                if not (size == 1 and phrase in STOP_WORDS):
                    self._link(phrase, seeds)
        seeds.dates = [
            date
            for month, day, year in DATE.findall(question)
            if (date := date_node(f"{year}-{MONTH_NUMBERS[month]:02d}-{int(day):02d}"))
            in self._graph
        ]
        return seeds

    def _link(self, phrase: str, seeds: Seeds) -> None:
        if f"source:{phrase}" in self._graph and f"source:{phrase}" not in seeds.sources:
            seeds.sources.append(f"source:{phrase}")
        entity = f"entity:{phrase}"
        if self._specificity.get(entity, 0) > 0:
            seeds.entities[entity] = self._specificity[entity]


class PersonalizedPageRank:
    def __init__(self, graph: nx.Graph) -> None:
        self._nodes = list(graph.nodes)
        self._positions = {node: position for position, node in enumerate(self._nodes)}
        adjacency = nx.to_scipy_sparse_array(graph, nodelist=self._nodes, weight="weight")
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        self._transition = sparse.diags(1 / np.maximum(degree, 1)) @ adjacency
        self._articles = np.array(
            [position for position, node in enumerate(self._nodes) if node.startswith("article:")]
        )

    def article_ranking(self, personalization: dict[str, float]) -> list[int]:
        restart = np.zeros(len(self._nodes))
        for node, weight in personalization.items():
            restart[self._positions[node]] = weight
        scores = restart.copy()
        for _ in range(PAGERANK_ITERATIONS):
            scores = (1 - DAMPING) * restart + DAMPING * (self._transition.T @ scores)
        article_scores = scores[self._articles]
        top = self._articles[np.argsort(-article_scores)[:RANKING_DEPTH]]
        return [int(self._nodes[position].removeprefix("article:")) for position in top]


def diversify_by_source(ranking: list[int], sources: list[str], graph: nx.Graph) -> list[int]:
    queues = [
        [article for article in ranking if graph.has_edge(f"article:{article}", source)]
        for source in sources
    ]
    ordered: list[int] = []
    while any(queues):
        for queue in queues:
            while queue and queue[0] in ordered:
                queue.pop(0)
            if queue:
                ordered.append(queue.pop(0))
    return ordered + [article for article in ranking if article not in ordered]


class GraphRetriever:
    def __init__(
        self,
        name: str,
        graph: nx.Graph,
        companions: Sequence[Retriever] = (),
        diversify: bool = True,
    ) -> None:
        self.name = name
        self._graph = graph
        self._parser = QueryParser(graph)
        self._pagerank = PersonalizedPageRank(graph)
        self._companions = companions
        self._diversify = diversify

    async def rank(self, question: str) -> Ranking:
        seeds = self._parser.parse(question)
        personalization = seeds.personalization()
        rankings = [self._pagerank.article_ranking(personalization)] if personalization else []
        rankings += [(await companion.rank(question)).articles for companion in self._companions]
        ranking = reciprocal_rank_fusion(rankings)
        sources = seeds.sources if self._diversify else []
        return Ranking(diversify_by_source(ranking, sources, self._graph))


class EarlyExitRetriever:
    def __init__(self, retriever: Retriever, index: ChunkIndex, min_similarity: float) -> None:
        self.name = f"{retriever.name}+exit"
        self._retriever = retriever
        self._index = index
        self._min_similarity = min_similarity

    async def rank(self, question: str) -> Ranking:
        if self._index.dense_scores(question).max() < self._min_similarity:
            return Ranking([], abstained=True)
        return await self._retriever.rank(question)
