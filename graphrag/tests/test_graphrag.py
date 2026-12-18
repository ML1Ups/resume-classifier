from types import SimpleNamespace

import numpy as np
import pytest

from graphrag.context import SentenceContext
from graphrag.data import Article, Chunk, Question, chunk_articles, sample_split
from graphrag.evaluate import Run, pareto_front, score
from graphrag.graph import Extraction, build_graph, normalize, parse_completion
from graphrag.retrieval import (
    ChunkIndex,
    PersonalizedPageRank,
    QueryParser,
    Ranking,
    diversify_by_source,
    reciprocal_rank_fusion,
)

ARTICLES = [
    Article(0, "FTX trial opens", "TechCrunch", "2023-10-03", "Sam Bankman-Fried faces trial."),
    Article(1, "SBF testifies", "The Verge", "2023-10-07", "Bankman-Fried spoke in court."),
    Article(2, "Fed holds rates", "Fortune", "2023-10-07", "The Federal Reserve held rates."),
]


@pytest.mark.parametrize(
    ("name", "normalized"),
    [("The Verge's", "verge"), ("Sam Bankman-Fried", "sam bankman-fried"), ("“AI”", "ai")],
)
def test_normalize_drops_article_possessive_and_quotes(name: str, normalized: str) -> None:
    assert normalize(name) == normalized


def test_parse_completion_reads_lines_and_skips_noise() -> None:
    text = "```\nE|FTX|ORGANIZATION\nR|Sam Bankman-Fried|Founded|FTX\nnot a line\nE||OTHER\n```"

    extraction = parse_completion(7, text, prompt_tokens=10, completion_tokens=5)

    assert extraction.entities == {"FTX": "ORGANIZATION", "Sam Bankman-Fried": "OTHER"}
    assert [(r.source, r.label, r.target) for r in extraction.relations] == [
        ("Sam Bankman-Fried", "founded", "FTX")
    ]
    assert (extraction.prompt_tokens, extraction.completion_tokens) == (10, 5)


def test_surname_is_merged_only_into_a_unique_full_name() -> None:
    unique = Extraction(0, {"Sam Bankman-Fried": "PERSON", "Bankman-Fried": "PERSON"})
    ambiguous = Extraction(0, {"Ann Lee": "PERSON", "Bo Lee": "PERSON", "Lee": "PERSON"})

    assert unique.canonical_names() == {"Bankman-Fried": "Sam Bankman-Fried"}
    assert ambiguous.canonical_names() == {}


@pytest.fixture
def graph():
    first = Extraction(0, {"Sam Bankman-Fried": "PERSON", "FTX": "ORGANIZATION"})
    first.add_relation("Sam Bankman-Fried", "founded", "FTX")
    second = Extraction(1, {"Sam Bankman-Fried": "PERSON", "Bankman-Fried": "PERSON"})
    third = Extraction(2, {"Federal Reserve": "ORGANIZATION"})
    return build_graph(ARTICLES, [first, second, third])


def test_graph_links_articles_to_sources_dates_and_merged_entities(graph) -> None:
    assert graph.has_edge("article:0", "source:techcrunch")
    assert graph.has_edge("article:1", "date:2023-10-07")
    assert graph.edges["article:1", "entity:sam bankman-fried"]["weight"] == 2
    assert "entity:bankman-fried" not in graph
    assert graph.edges["entity:sam bankman-fried", "entity:ftx"]["relations"] == ["founded"]


def test_query_parser_finds_entities_sources_and_dates(graph) -> None:
    seeds = QueryParser(graph).parse(
        "What did The Verge report about Sam Bankman-Fried on October 7, 2023?"
    )

    assert set(seeds.entities) == {"entity:sam bankman-fried"}
    assert seeds.sources == ["source:verge"]
    assert seeds.dates == ["date:2023-10-07"]


def test_personalized_pagerank_ranks_articles_near_seeds_first(graph) -> None:
    ranking = PersonalizedPageRank(graph).article_ranking({"entity:ftx": 1.0})

    assert ranking[0] == 0
    assert ranking.index(1) < ranking.index(2)


def test_diversify_by_source_takes_articles_from_each_source_in_turn(graph) -> None:
    ranking = diversify_by_source([0, 2, 1], ["source:verge", "source:techcrunch"], graph)

    assert ranking == [1, 0, 2]


def test_reciprocal_rank_fusion_prefers_articles_ranked_high_everywhere() -> None:
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4], [2, 3]]) == [2, 1, 3, 4]


def test_score_counts_retrieval_facts_tokens_and_abstentions() -> None:
    found = Question(
        "q1", "inference_query", "a", frozenset({0, 1}), ("Sam Bankman-Fried faces trial",)
    )
    missed = Question(
        "q2", "temporal_query", "a", frozenset({2}), ("The Federal Reserve held rates",)
    )
    null = Question("q3", "null_query", "Insufficient information.", frozenset(), ())
    runs = [
        Run(found, Ranking([1, 0]), {1: "Sam Bankman-Fried faces trial today"}),
        Run(missed, Ranking([0, 2]), {1: "Nothing relevant here"}),
        Run(null, Ranking([], abstained=True), {1: ""}),
    ]

    result = score(runs, k=1)

    assert result.recall == pytest.approx(0.25)
    assert result.hit == pytest.approx(0.5)
    assert result.full_recall == 0
    assert result.mrr == pytest.approx(0.75)
    assert result.fact_recall == pytest.approx(0.5)
    assert result.null_abstained == 1
    assert result.answerable_abstained == 0


def test_pareto_front_keeps_only_points_not_dominated() -> None:
    points = [(100, 0.5), (200, 0.4), (300, 0.7), (50, 0.2), (300, 0.6)]

    assert pareto_front(points) == [(50, 0.2), (100, 0.5), (300, 0.7)]


def test_sentence_context_keeps_matching_sentences_within_budget() -> None:
    article = Article(0, "Rates", "Fortune", "2023-10-07", "Markets were calm. The Fed held rates.")
    other = Article(1, "Derby", "Sky Sports", "2023-10-08", "Arsenal won the derby.")
    chunks = [Chunk(article, article.body)] + [Chunk(other, other.body)] * 3
    index = ChunkIndex(chunks, np.ones((len(chunks), 2)), SimpleNamespace())

    context = SentenceContext(index, [article], budget=8).build(
        "Why did the Fed hold rates?", Ranking([0]), k=1
    )

    assert context == "Rates | Fortune | 2023-10-07\nThe Fed held rates."


def test_chunks_overlap_and_splits_keep_types_balanced() -> None:
    article = Article(0, "t", "s", "2023-10-01", " ".join(map(str, range(400))))
    questions = [
        Question(str(i), kind, "a", frozenset(), ())
        for i in range(8)
        for kind in ("inference_query", "comparison_query", "temporal_query", "null_query")
    ]

    chunks = chunk_articles([article])
    split = sample_split(questions, per_type=2, seed=0)

    assert [chunk.text.split()[0] for chunk in chunks] == ["0", "150", "300"]
    assert [q.type for q in split].count("null_query") == 2
    assert split == sample_split(questions, per_type=2, seed=0)
