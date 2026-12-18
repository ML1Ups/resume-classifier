import asyncio
import gzip
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import networkx as nx
import spacy

from graphrag.data import Article
from graphrag.llm import Gateway

NER_LABELS = frozenset(
    {"PERSON", "ORG", "GPE", "LOC", "NORP", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "FAC"}
)
CO_OCCURRENCE = "co-occurs with"
MAX_SENTENCE_ENTITIES = 8
EXTRACTION_PROMPT = """\
Extract a knowledge graph from the news article.
Output one item per line and nothing else:
E|<entity name>|<PERSON, ORGANIZATION, PRODUCT, EVENT, LOCATION or OTHER>
R|<entity name>|<relation in 1-4 words>|<entity name>
Use full canonical names. At most 20 entities and 20 relations, only facts stated in the article."""
POSSESSIVE = re.compile(r"['\u2019]s\b")
NOT_NAME_CHARACTER = re.compile(r"[^\w\s&+.-]")


def normalize(name: str) -> str:
    words = NOT_NAME_CHARACTER.sub(" ", POSSESSIVE.sub("", name.lower())).split()
    if words[:1] == ["the"]:
        words = words[1:]
    return " ".join(words).strip(" .-")


def article_node(article_id: int) -> str:
    return f"article:{article_id}"


def entity_node(name: str) -> str:
    return f"entity:{normalize(name)}"


def source_node(outlet: str) -> str:
    return f"source:{normalize(outlet)}"


def date_node(day: str) -> str:
    return f"date:{day}"


@dataclass(frozen=True)
class Relation:
    source: str
    label: str
    target: str


@dataclass
class Extraction:
    article: int
    entities: dict[str, str] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add_entity(self, name: str, entity_type: str) -> None:
        if normalize(name):
            self.entities.setdefault(name, entity_type)

    def add_relation(self, source: str, label: str, target: str) -> None:
        if normalize(source) and normalize(target) and normalize(source) != normalize(target):
            self.add_entity(source, "OTHER")
            self.add_entity(target, "OTHER")
            self.relations.append(Relation(source, label.strip().lower(), target))

    def canonical_names(self) -> dict[str, str]:
        people = [name for name, kind in self.entities.items() if kind in {"PERSON", "PER"}]
        full_names = [name for name in people if len(normalize(name).split()) > 1]
        mapping = {}
        for name in people:
            words = normalize(name).split()
            matches = {full for full in full_names if normalize(full).split()[-1:] == words}
            if len(words) == 1 and len(matches) == 1:
                mapping[name] = matches.pop()
        return mapping


def parse_completion(
    article: int, text: str, prompt_tokens: int, completion_tokens: int
) -> Extraction:
    extraction = Extraction(
        article, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|")]
        match parts:
            case ["E", name, entity_type]:
                extraction.add_entity(name, entity_type.upper())
            case ["R", source, label, target]:
                extraction.add_relation(source, label, target)
    return extraction


def extract_with_ner(articles: list[Article]) -> list[Extraction]:
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    extractions = []
    for article, document in zip(articles, nlp.pipe(a.body for a in articles), strict=True):
        extraction = Extraction(article.id)
        for sentence in document.sents:
            names = [ent.text for ent in sentence.ents if ent.label_ in NER_LABELS]
            for ent in sentence.ents:
                if ent.label_ in NER_LABELS:
                    extraction.add_entity(ent.text, ent.label_)
            unique = list(dict.fromkeys(names))[:MAX_SENTENCE_ENTITIES]
            for source, target in combinations(unique, 2):
                extraction.add_relation(source, CO_OCCURRENCE, target)
        extractions.append(extraction)
    return extractions


async def extract_with_llm(
    articles: list[Article], gateway: Gateway, cache: Path
) -> list[Extraction]:
    done = {record["article"]: record for record in read_jsonl(cache)}

    async def extract(article: Article) -> None:
        text = f"Title: {article.title}\nSource: {article.source}\nPublished: {article.published}"
        completion = await gateway.complete(EXTRACTION_PROMPT, f"{text}\n\n{article.body}")
        done[article.id] = {
            "article": article.id,
            "text": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
        }
        with gzip.open(cache, "at") as file:
            file.write(json.dumps(done[article.id]) + "\n")

    await asyncio.gather(*(extract(a) for a in articles if a.id not in done))
    return [
        parse_completion(
            record["article"], record["text"], record["prompt_tokens"], record["completion_tokens"]
        )
        for record in sorted(done.values(), key=lambda record: record["article"])
    ]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt") as file:
        return [json.loads(line) for line in file]


def build_graph(articles: list[Article], extractions: Iterable[Extraction]) -> nx.Graph:
    graph = nx.Graph()
    for article in articles:
        node = article_node(article.id)
        graph.add_node(node, kind="article", label=article.title)
        graph.add_node(source_node(article.outlet), kind="source", label=article.outlet)
        graph.add_node(date_node(article.published), kind="date", label=article.published)
        graph.add_edge(node, source_node(article.outlet), kind="published_by", weight=1)
        graph.add_edge(node, date_node(article.published), kind="published_on", weight=1)
    for extraction in extractions:
        canonical = extraction.canonical_names()
        article = article_node(extraction.article)
        for name, entity_type in extraction.entities.items():
            node = entity_node(canonical.get(name, name))
            graph.add_node(node, kind="entity", label=canonical.get(name, name), type=entity_type)
            add_weight(graph, article, node, "mentions")
        for relation in extraction.relations:
            source = entity_node(canonical.get(relation.source, relation.source))
            target = entity_node(canonical.get(relation.target, relation.target))
            if source == target:
                continue
            add_weight(graph, source, target, "related")
            labels = graph.edges[source, target].setdefault("relations", [])
            if relation.label not in labels:
                labels.append(relation.label)
    return graph


def union_graph(first: nx.Graph, second: nx.Graph) -> nx.Graph:
    union = nx.compose(first, second)
    for source, target, data in union.edges(data=True):
        data["weight"] = sum(
            graph.edges[source, target]["weight"]
            for graph in (first, second)
            if graph.has_edge(source, target)
        )
    return union


def add_weight(graph: nx.Graph, source: str, target: str, kind: str) -> None:
    if graph.has_edge(source, target):
        graph.edges[source, target]["weight"] += 1
    else:
        graph.add_edge(source, target, kind=kind, weight=1)


def save_graph(graph: nx.Graph, path: Path) -> None:
    with gzip.open(path, "wt") as file:
        json.dump(nx.node_link_data(graph, edges="edges"), file)


def load_graph(path: Path) -> nx.Graph:
    with gzip.open(path, "rt") as file:
        return nx.node_link_graph(json.load(file), edges="edges")


def graph_stats(graph: nx.Graph, extractions: list[Extraction]) -> dict[str, object]:
    raw_names = {normalize(name) for e in extractions for name in e.entities}
    return {
        "nodes": dict(Counter(kind for _, kind in graph.nodes(data="kind"))),
        "edges": dict(Counter(kind for *_, kind in graph.edges(data="kind"))),
        "entity_names_before_merge": len(raw_names),
        "indexing_prompt_tokens": sum(e.prompt_tokens for e in extractions),
        "indexing_completion_tokens": sum(e.completion_tokens for e in extractions),
    }
