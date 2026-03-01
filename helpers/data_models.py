from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List


class EntityType(Enum):
    """Enum for different types of entities in the knowledge graph."""
    PRD = "PRD"
    FEATURE = "Feature"
    API = "API"
    SERVICE = "Service"
    FUNCTION = "Function"
    INCIDENT = "Incident"
    TEAM = "Team"
    TEST = "Test"
    USER_ROLE = "User Role"
    CODE_FILE = "Code File"
    ISSUE = "Issue"
    UNKNOWN = "Unknown"


class RelationshipType(Enum):
    """Enum for different types of relationships between entities."""
    LINKED_TO = "linked_to"
    IMPLEMENTS = "implements"
    DEPENDS_ON = "depends_on"
    HAS_RISK = "has_risk"
    OWNED_BY = "owned_by"
    TESTS = "tests"
    CONTAINS = "contains"
    AFFECTS = "affects"
    MENTIONS = "mentions"
    CALLS = "calls"
    MAY_AFFECT = "may_affect"


@dataclass
class KGNode:
    """Represents a node in the Knowledge Graph."""
    id: str
    label: str
    type: EntityType
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "id": self.id,
            "label": self.label,
            "type": self.type.value,
            "metadata": self.metadata,
        }


@dataclass
class KGRelationship:
    """Represents a relationship (edge) in the Knowledge Graph."""
    source: str  # ID of the source node
    target: str  # ID of the target node
    type: RelationshipType
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "source": self.source,
            "target": self.target,
            "type": self.type.value,
            "metadata": self.metadata,
        }


class KnowledgeGraph:
    """
    Represents the entire knowledge graph, containing all nodes and relationships.
    """
    def __init__(self):
        self.nodes: Dict[str, KGNode] = {}
        self.edges: List[KGRelationship] = []
        self._relationship_set = set() # For fast de-duplication

    def add_node(self, node: KGNode):
        """
        Adds a node to the graph, preventing duplicates based on node ID.
        """
        if node.id not in self.nodes:
            self.nodes[node.id] = node

    def add_relationship(self, relationship: KGRelationship):
        """
        Adds a relationship to the graph, preventing duplicates.
        """
        # Create a unique tuple representation for the relationship
        rel_tuple = (relationship.source, relationship.target, relationship.type)
        if rel_tuple not in self._relationship_set:
            self.edges.append(relationship)
            self._relationship_set.add(rel_tuple)

    def to_dict(self):
        return {
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [rel.to_dict() for rel in self.edges],
        }

    def merge(self, other_graph: 'KnowledgeGraph'):
        for node in other_graph.nodes.values():
            self.add_node(node)
        for rel in other_graph.edges:
            self.add_relationship(rel)

    def validate_relationships(self):
        """
        Filters out relationships that point to non-existent nodes.
        This should be called once at the end.
        """
        valid_relationships = []
        for rel in self.edges:
            if rel.source in self.nodes and rel.target in self.nodes:
                valid_relationships.append(rel)
            # else:
            #     print(f"Warning: Dropping invalid relationship from '{rel.source}' to '{rel.target}'.")
        
        original_count = len(self.edges)
        self.edges = valid_relationships
        # print(f"Validated relationships: Kept {len(self.edges)}, Dropped {original_count - len(self.edges)}") 