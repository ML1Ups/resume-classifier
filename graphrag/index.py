import argparse
import asyncio
import json

import numpy as np
from fastembed import TextEmbedding

from graphrag.data import ARTIFACTS_DIR, chunk_articles, load_articles
from graphrag.graph import (
    build_graph,
    extract_with_llm,
    extract_with_ner,
    graph_stats,
    save_graph,
)
from graphrag.llm import Gateway

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_EXTRACTIONS = ARTIFACTS_DIR / "llm_extractions.jsonl.gz"


def embed_chunks() -> dict[str, object]:
    chunks = chunk_articles(load_articles())
    model = TextEmbedding(EMBEDDING_MODEL)
    vectors = np.array(
        list(model.embed([chunk.indexed_text for chunk in chunks])), dtype=np.float32
    )
    np.save(ARTIFACTS_DIR / "chunk_embeddings.npy", vectors)
    return {"chunks": len(chunks), "dimensions": vectors.shape[1]}


def index_graph(kind: str) -> dict[str, object]:
    articles = load_articles()
    if kind == "ner":
        extractions = extract_with_ner(articles)
    else:
        extractions = asyncio.run(extract_with_llm(articles, Gateway.from_env(), LLM_EXTRACTIONS))
    graph = build_graph(articles, extractions)
    save_graph(graph, ARTIFACTS_DIR / f"graph_{kind}.json.gz")
    stats = graph_stats(graph, extractions)
    (ARTIFACTS_DIR / f"graph_{kind}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MultiHopRAG indexes")
    parser.add_argument("target", choices=["embeddings", "ner", "llm"])
    target = parser.parse_args().target
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    stats = embed_chunks() if target == "embeddings" else index_graph(target)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
