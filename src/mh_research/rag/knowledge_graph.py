"""NetworkX-backed clinical knowledge graph."""

from __future__ import annotations

from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


class KnowledgeGraph:
    """
    Directed knowledge graph for clinical entity relationships.
    Uses NetworkX DiGraph internally; abstracted for future Neo4j swap.

    Node attributes: {type, description, domain, confidence}
    Edge attributes: {relation_type, weight, source_doc, confidence}
    """

    RELATION_TYPES = [
        "causes",
        "indicates",
        "differentiates",
        "comorbid_with",
        "measured_by",
        "treated_by",
        "excludes",
        "subtype_of",
    ]

    def __init__(self):
        import networkx as nx
        self._graph = nx.DiGraph()

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        description: str,
        domain: str,
        confidence: float = 1.0,
    ) -> None:
        """Add a node to the graph."""
        self._graph.add_node(
            entity_id,
            type=entity_type,
            description=description,
            domain=domain,
            confidence=confidence,
        )

    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
        source_doc: str = "",
        confidence: float = 1.0,
    ) -> None:
        """Add a directed edge between two entities."""
        if relation_type not in self.RELATION_TYPES:
            logger.warning("unknown relation_type", relation_type=relation_type)
        self._graph.add_edge(
            source_id,
            target_id,
            relation_type=relation_type,
            weight=weight,
            source_doc=source_doc,
            confidence=confidence,
        )

    def multi_hop_query(
        self,
        start_entity_id: str,
        max_hops: int = 2,
        relation_filter: list[str] | None = None,
    ) -> list[list[str]]:
        """
        Return all paths from start_entity_id up to max_hops.
        Each path is a list of entity IDs.
        If relation_filter provided, only traverse edges of those types.
        """
        if start_entity_id not in self._graph:
            return []

        paths: list[list[str]] = []

        def dfs(current: str, path: list[str], hops_left: int) -> None:
            if hops_left == 0:
                return
            for neighbor in self._graph.successors(current):
                edge_data = self._graph.edges[current, neighbor]
                if relation_filter and edge_data.get("relation_type") not in relation_filter:
                    continue
                new_path = path + [neighbor]
                paths.append(new_path)
                dfs(neighbor, new_path, hops_left - 1)

        dfs(start_entity_id, [start_entity_id], max_hops)
        return paths

    def get_entity(self, entity_id: str) -> dict | None:
        """Return node attributes for an entity_id, or None if not found."""
        if entity_id not in self._graph:
            return None
        return dict(self._graph.nodes[entity_id])

    def get_neighbors(
        self,
        entity_id: str,
        relation_type: str | None = None,
    ) -> list[tuple[str, dict]]:
        """Return (neighbor_id, edge_attrs) for all outgoing neighbors."""
        if entity_id not in self._graph:
            return []
        result = []
        for neighbor in self._graph.successors(entity_id):
            edge_data = dict(self._graph.edges[entity_id, neighbor])
            if relation_type is None or edge_data.get("relation_type") == relation_type:
                result.append((neighbor, edge_data))
        return result

    def find_entities_by_type(self, entity_type: str) -> list[str]:
        """Return all entity IDs of the given type."""
        return [
            n for n, attrs in self._graph.nodes(data=True)
            if attrs.get("type") == entity_type
        ]

    def save_graphml(self, path: str | Path) -> None:
        """Persist graph to GraphML format."""
        import networkx as nx
        nx.write_graphml(self._graph, str(path))
        logger.info("saved graph", path=str(path))

    def load_graphml(self, path: str | Path) -> None:
        """Load graph from GraphML file."""
        import networkx as nx
        self._graph = nx.read_graphml(str(path))
        logger.info("loaded graph", path=str(path), nodes=self.node_count(), edges=self.edge_count())

    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def seed_neuropsychology_base(self) -> None:
        """
        Seed a minimal clinical knowledge graph for neuropsychology.
        Adds core entities and relationships for the demo case.
        """
        domain = "neuropsychology"

        entities = [
            ("mild_TBI", "diagnosis", "Mild traumatic brain injury from concussion or head trauma", domain),
            ("mild_neurocognitive_disorder", "diagnosis", "Mild NCD with objective evidence of modest cognitive decline", domain),
            ("major_neurocognitive_disorder", "diagnosis", "Major NCD with significant cognitive decline interfering with daily independence", domain),
            ("depression", "diagnosis", "Major depressive disorder or persistent depressive disorder", domain),
            ("PTSD", "diagnosis", "Post-traumatic stress disorder following traumatic event", domain),
            ("sleep_disruption", "symptom", "Disturbed sleep patterns including insomnia and hypersomnia", domain),
            ("WAIS_IV", "test", "Wechsler Adult Intelligence Scale Fourth Edition — cognitive assessment battery", domain),
            ("WMS_IV", "test", "Wechsler Memory Scale Fourth Edition — memory assessment battery", domain),
            ("working_memory_deficit", "symptom", "Impaired ability to hold and manipulate information in short-term storage", domain),
            ("processing_speed_deficit", "symptom", "Slowed information processing speed on cognitive tasks", domain),
            ("verbal_ability_preserved", "symptom", "Intact verbal reasoning and crystallized intelligence despite other deficits", domain),
            ("post_concussion_syndrome", "syndrome", "Persistent symptoms following concussion including cognitive and somatic complaints", domain),
        ]

        for eid, etype, desc, dom in entities:
            self.add_entity(eid, etype, desc, dom)

        relations = [
            ("mild_TBI", "mild_neurocognitive_disorder", "causes", 0.8),
            ("mild_TBI", "post_concussion_syndrome", "causes", 0.9),
            ("mild_TBI", "working_memory_deficit", "causes", 0.7),
            ("mild_TBI", "processing_speed_deficit", "causes", 0.7),
            ("mild_neurocognitive_disorder", "major_neurocognitive_disorder", "subtype_of", 0.6),
            ("depression", "working_memory_deficit", "comorbid_with", 0.8),
            ("depression", "processing_speed_deficit", "comorbid_with", 0.7),
            ("PTSD", "sleep_disruption", "causes", 0.9),
            ("PTSD", "working_memory_deficit", "comorbid_with", 0.7),
            ("WAIS_IV", "working_memory_deficit", "measured_by", 1.0),
            ("WAIS_IV", "processing_speed_deficit", "measured_by", 1.0),
            ("WAIS_IV", "verbal_ability_preserved", "measured_by", 1.0),
            ("WMS_IV", "working_memory_deficit", "measured_by", 1.0),
            ("working_memory_deficit", "mild_neurocognitive_disorder", "indicates", 0.7),
            ("processing_speed_deficit", "mild_neurocognitive_disorder", "indicates", 0.7),
            ("verbal_ability_preserved", "major_neurocognitive_disorder", "excludes", 0.6),
            ("sleep_disruption", "processing_speed_deficit", "causes", 0.5),
            ("mild_neurocognitive_disorder", "major_neurocognitive_disorder", "differentiates", 0.8),
        ]

        for src, tgt, rel, weight in relations:
            self.add_relation(src, tgt, rel, weight=weight)

        logger.info(
            "seeded neuropsychology base graph",
            nodes=self.node_count(),
            edges=self.edge_count(),
        )
