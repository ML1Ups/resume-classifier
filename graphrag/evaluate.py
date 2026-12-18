import argparse
import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
from fastembed import TextEmbedding

from graphrag.context import ChunkContext, Context, SentenceContext
from graphrag.data import (
    ARTIFACTS_DIR,
    Article,
    Question,
    chunk_articles,
    count_tokens,
    load_articles,
    load_questions,
    test_and_dev_splits,
)
from graphrag.graph import load_graph, union_graph
from graphrag.index import EMBEDDING_MODEL
from graphrag.retrieval import (
    EXIT_SIMILARITY,
    Bm25Retriever,
    ChunkIndex,
    DenseRetriever,
    EarlyExitRetriever,
    FusionRetriever,
    GraphRetriever,
    Ranking,
    Retriever,
)

K_VALUES = (2, 4, 6, 8, 10)
REPORTED_K = 4
MRR_DEPTH = 10
SENTENCE_BUDGETS = (64, 128)
FACT_COVERAGE = 0.8
ANSWERABLE_TYPES = ("inference_query", "comparison_query", "temporal_query")
WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Score:
    recall: float
    hit: float
    full_recall: float
    mrr: float
    fact_recall: float
    tokens: float
    null_abstained: float
    answerable_abstained: float


@dataclass(frozen=True)
class Run:
    question: Question
    ranking: Ranking
    contexts: dict[int, str]

    def found(self, k: int) -> int:
        return len(set(self.ranking.articles[:k]) & self.question.evidence)

    def reciprocal_rank(self) -> float:
        positions = enumerate(self.ranking.articles[:MRR_DEPTH], start=1)
        return next((1 / p for p, a in positions if a in self.question.evidence), 0.0)

    def fact_recall(self, k: int) -> float:
        context = trigrams(self.contexts[k])
        return float(
            np.mean(
                [
                    len(trigrams(fact) & context) / len(trigrams(fact)) >= FACT_COVERAGE
                    for fact in self.question.facts
                ]
            )
        )

    def tokens(self, k: int) -> int:
        return self.ranking.llm_tokens + count_tokens(self.contexts[k])


def trigrams(text: str) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return set(zip(words, words[1:], words[2:], strict=False))


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def score(runs: list[Run], k: int) -> Score:
    answerable = [run for run in runs if run.question.answerable]
    nulls = [run for run in runs if not run.question.answerable]
    return Score(
        recall=mean([run.found(k) / len(run.question.evidence) for run in answerable]),
        hit=mean([run.found(k) > 0 for run in answerable]),
        full_recall=mean([run.found(k) == len(run.question.evidence) for run in answerable]),
        mrr=mean([run.reciprocal_rank() for run in answerable]),
        fact_recall=mean([run.fact_recall(k) for run in answerable]),
        tokens=mean([run.tokens(k) for run in runs]),
        null_abstained=mean([run.ranking.abstained for run in nulls]),
        answerable_abstained=mean([run.ranking.abstained for run in answerable]),
    )


async def evaluate(
    retriever: Retriever, context: Context, questions: list[Question]
) -> dict[str, object]:
    runs = []
    for question in questions:
        ranking = await retriever.rank(question.text)
        contexts = {k: context.build(question.text, ranking, k) for k in K_VALUES}
        runs.append(Run(question, ranking, contexts))
    return {
        "retriever": retriever.name,
        "context": context.name,
        "by_k": {k: asdict(score(runs, k)) for k in K_VALUES},
        "by_type": {
            kind: asdict(score([run for run in runs if run.question.type == kind], REPORTED_K))
            for kind in ANSWERABLE_TYPES
        },
    }


def build_configs(index: ChunkIndex, articles: list[Article]) -> list[tuple[Retriever, Context]]:
    chunks = ChunkContext(index)
    dense, bm25 = DenseRetriever(index), Bm25Retriever(index)
    configs: list[tuple[Retriever, Context]] = [
        (dense, chunks),
        (bm25, chunks),
        (bm25, SentenceContext(index, articles, SENTENCE_BUDGETS[0])),
        (FusionRetriever("bm25+dense", [bm25, dense]), chunks),
    ]
    graphs = {kind: load_graph(ARTIFACTS_DIR / f"graph_{kind}.json.gz") for kind in ("ner", "llm")}
    union = union_graph(graphs["ner"], graphs["llm"])
    configs.append((GraphRetriever("graph_union+bm25+dense", union, [bm25, dense]), chunks))
    for kind, graph in graphs.items():
        hybrid = GraphRetriever(f"graph_{kind}+bm25+dense", graph, [bm25, dense])
        early_exit = EarlyExitRetriever(hybrid, index, EXIT_SIMILARITY)
        configs += [
            (GraphRetriever(f"graph_{kind}", graph), chunks),
            (GraphRetriever(f"graph_{kind}_no_sources", graph, diversify=False), chunks),
            (GraphRetriever(f"graph_{kind}+dense", graph, [dense]), chunks),
            (GraphRetriever(f"graph_{kind}+bm25", graph, [bm25]), chunks),
            (hybrid, chunks),
            (early_exit, chunks),
        ]
        configs += [
            (retriever, SentenceContext(index, articles, budget))
            for retriever in (hybrid, early_exit)
            for budget in SENTENCE_BUDGETS
        ]
    return configs


async def run(split: str) -> dict[str, object]:
    articles = load_articles()
    test, dev = test_and_dev_splits(load_questions(articles))
    index = ChunkIndex(
        chunk_articles(articles),
        np.load(ARTIFACTS_DIR / "chunk_embeddings.npy"),
        TextEmbedding(EMBEDDING_MODEL),
    )
    questions = test if split == "test" else dev
    results = {}
    for retriever, context in build_configs(index, articles):
        results[f"{retriever.name} | {context.name}"] = await evaluate(
            retriever, context, questions
        )
    return results


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    front, best = [], -1.0
    for tokens, quality in sorted(points, key=lambda point: (point[0], -point[1])):
        if quality > best:
            front.append((tokens, quality))
            best = quality
    return front


PLOTTED = {
    "dense | chunks": ("#9e9e9e", "-"),
    "bm25 | chunks": ("#616161", "-"),
    "bm25+dense | chunks": ("#212121", "-"),
    "bm25 | sentences64": ("#616161", "--"),
    "graph_ner | chunks": ("#fdae6b", "-"),
    "graph_llm | chunks": ("#a1d99b", "-"),
    "graph_llm+bm25+dense | chunks": ("#31a354", "-"),
    "graph_union+bm25+dense | chunks": ("#756bb1", "-"),
    "graph_ner+bm25+dense | chunks": ("#e6550d", "-"),
    "graph_ner+bm25+dense | sentences64": ("#e6550d", "--"),
    "graph_ner+bm25+dense | sentences128": ("#e6550d", ":"),
    "graph_ner+bm25+dense+exit | sentences64": ("#a63603", "-."),
}


def plot_pareto(results: dict[str, dict], path: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    panels = [
        ("recall", "Recall@k статей-доказательств"),
        ("fact_recall", "Доля фактов-доказательств в контексте"),
    ]
    for axis, (metric, title) in zip(axes, panels, strict=True):
        points = []
        for name, (color, style) in PLOTTED.items():
            series = [(s["tokens"], s[metric]) for s in results[name]["by_k"].values()]
            points += series
            axis.plot(*zip(*series, strict=True), style, color=color, marker="o", label=name)
        front = pareto_front(points)
        axis.plot(*zip(*front, strict=True), color="black", alpha=0.25, linewidth=6)
        axis.set_xlabel("Токенов на запрос: контекст при k = 2, 4, 6, 8, 10")
        axis.set_title(title)
        axis.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    figure.suptitle(
        "MultiHopRAG, 400 вопросов: качество поиска и расход токенов (серая полоса — Парето-фронт)"
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.97))
    figure.savefig(path, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrievers on MultiHopRAG")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split
    results = asyncio.run(run(split))
    (ARTIFACTS_DIR / f"results_{split}.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_pareto(results, str(ARTIFACTS_DIR / f"pareto_{split}.png"))
    for name, result in results.items():
        at = result["by_k"][REPORTED_K]
        print(
            f"{name:42} R {at['recall']:.3f} H {at['hit']:.3f} Full {at['full_recall']:.3f} "
            f"MRR {at['mrr']:.3f} Facts {at['fact_recall']:.3f} tok {at['tokens']:.0f} "
            f"null {at['null_abstained']:.2f} ans {at['answerable_abstained']:.2f}"
        )


if __name__ == "__main__":
    main()
