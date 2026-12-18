import argparse
import json
from pathlib import Path

import networkx as nx
from pyvis.network import Network

from graphrag.data import ARTIFACTS_DIR
from graphrag.graph import entity_node, load_graph

MAX_NODES = 60
COLORS = {"article": "#4e79a7", "entity": "#f28e2b", "source": "#59a14f", "date": "#b07aa1"}


def neighbourhood(graph: nx.Graph, center: str) -> nx.Graph:
    nodes = [center]
    for neighbour in sorted(graph[center], key=lambda n: graph.degree(n), reverse=True):
        nodes.append(neighbour)
        if graph.nodes[neighbour]["kind"] == "article":
            nodes += [n for n in graph[neighbour] if graph.nodes[n]["kind"] != "entity"]
    return graph.subgraph(list(dict.fromkeys(nodes))[:MAX_NODES])


def render(subgraph: nx.Graph, path: Path) -> None:
    network = Network(height="800px", width="100%", notebook=False, cdn_resources="remote")
    for node, data in subgraph.nodes(data=True):
        network.add_node(
            node, label=data["label"][:40], title=data["label"], color=COLORS[data["kind"]]
        )
    for source, target, data in subgraph.edges(data=True):
        title = ", ".join(data.get("relations", [])) or data["kind"]
        network.add_edge(source, target, title=title, label=title[:30], value=data["weight"])
    network.write_html(str(path))


def summary(graph: nx.Graph, kind: str) -> dict[str, object]:
    stats = json.loads((ARTIFACTS_DIR / f"graph_{kind}_stats.json").read_text())
    entities = [n for n, k in graph.nodes(data="kind") if k == "entity"]
    top = sorted(entities, key=lambda n: graph.degree(n), reverse=True)[:10]
    relations = [
        f"{graph.nodes[a]['label']} —{data['relations'][0]}→ {graph.nodes[b]['label']}"
        for a, b, data in graph.edges(data=True)
        if data["kind"] == "related"
    ]
    return stats | {
        "top_entities": [graph.nodes[n]["label"] for n in top],
        "relation_examples": relations[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the MultiHopRAG knowledge graph")
    parser.add_argument("--graph", choices=["ner", "llm"], default="llm")
    parser.add_argument("--entity")
    arguments = parser.parse_args()
    graph = load_graph(ARTIFACTS_DIR / f"graph_{arguments.graph}.json.gz")
    print(json.dumps(summary(graph, arguments.graph), indent=2, ensure_ascii=False))
    if arguments.entity:
        name = entity_node(arguments.entity).removeprefix("entity:").replace(" ", "_")
        path = ARTIFACTS_DIR / f"graph_{arguments.graph}_{name}.html"
        render(neighbourhood(graph, entity_node(arguments.entity)), path)
        print("Подграф:", path)


if __name__ == "__main__":
    main()
