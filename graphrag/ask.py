import argparse
import asyncio

import numpy as np
from fastembed import TextEmbedding

from graphrag.context import SentenceContext
from graphrag.data import ARTIFACTS_DIR, chunk_articles, count_tokens, load_articles
from graphrag.graph import load_graph
from graphrag.index import EMBEDDING_MODEL
from graphrag.llm import Gateway
from graphrag.retrieval import (
    EXIT_SIMILARITY,
    Bm25Retriever,
    ChunkIndex,
    DenseRetriever,
    EarlyExitRetriever,
    GraphRetriever,
    QueryParser,
)

ANSWER_PROMPT = """\
Answer the question using only the context, in a few words. Answer Yes or No to yes/no
questions, judging from what the reports say. Answer exactly "Insufficient information."
only if the context does not mention what the question is about."""


async def ask(question: str, graph_kind: str, k: int, budget: int) -> None:
    articles = load_articles()
    graph = load_graph(ARTIFACTS_DIR / f"graph_{graph_kind}.json.gz")
    index = ChunkIndex(
        chunk_articles(articles),
        np.load(ARTIFACTS_DIR / "chunk_embeddings.npy"),
        TextEmbedding(EMBEDDING_MODEL),
    )
    seeds = QueryParser(graph).parse(question)
    print("Сущности:", ", ".join(sorted(seeds.entities, key=seeds.entities.get, reverse=True)[:10]))
    print("Издания:", ", ".join(seeds.sources) or "—", "| Даты:", ", ".join(seeds.dates) or "—")
    hybrid = GraphRetriever("hybrid", graph, [Bm25Retriever(index), DenseRetriever(index)])
    ranking = await EarlyExitRetriever(hybrid, index, EXIT_SIMILARITY).rank(question)
    if ranking.abstained:
        print("Ранний выход: в корпусе нет похожих статей, LLM не вызывается, 0 токенов")
        return
    for position, article_id in enumerate(ranking.articles[:k], start=1):
        article = articles[article_id]
        print(f"{position}. [{article.source}, {article.published}] {article.title}")
    context = SentenceContext(index, articles, budget).build(question, ranking, k)
    print(f"Контекст: {count_tokens(context)} токенов")
    completion = await Gateway.from_env().complete(
        ANSWER_PROMPT, f"Context:\n{context}\n\nQuestion: {question}"
    )
    print("Ответ:", completion.text.strip())
    print(f"Токенов LLM: {completion.prompt_tokens} + {completion.completion_tokens}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a MultiHopRAG question with GraphRAG")
    parser.add_argument("question")
    parser.add_argument("--graph", choices=["ner", "llm"], default="ner")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--budget", type=int, default=128)
    arguments = parser.parse_args()
    asyncio.run(ask(arguments.question, arguments.graph, arguments.k, arguments.budget))


if __name__ == "__main__":
    main()
