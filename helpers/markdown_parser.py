import re
import spacy
from pathlib import Path
from helpers.base_parser import BaseParser
from helpers.data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType

class MarkdownParser(BaseParser):
    """Parses Markdown documents, such as incident reports."""

    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        # Reuse some patterns, but could be specific for markdown
        self.entity_patterns = {
            EntityType.SERVICE: r'\*\*([A-Z][a-zA-Z]+Service)\*\*',
            EntityType.FUNCTION: r'`([a-zA-Z_]+\(\))`',
            EntityType.PRD: r'\*\*(PRD-\d+)\*\*',
            EntityType.INCIDENT: r'\b(INC-\d+)\b',
        }

    def parse(self, file_path: str, existing_kg: KnowledgeGraph) -> KnowledgeGraph:
        """
        Scans a markdown file for mentions of existing entity labels and creates
        'MENTIONS' or 'AFFECTS' relationships.
        """
        kg_fragment = KnowledgeGraph()
        file_id = Path(file_path).stem
        
        with open(file_path, 'r') as f:
            content = f.read()

        # Add the document itself as a node. Assuming it's an INCIDENT report.
        doc_node = KGNode(id=file_id, label=file_id, type=EntityType.INCIDENT, metadata={"path": file_path})
        kg_fragment.add_node(doc_node)

        if not existing_kg:
            return kg_fragment

        # Link to existing nodes from the code KG
        for node in existing_kg.nodes.values():
            if re.search(r'\b' + re.escape(node.label) + r'\b', content, re.IGNORECASE):
                # Check for specific "Affected Service" context
                if f"Affected Service: **{node.label}**" in content:
                    rel_type = RelationshipType.AFFECTS
                else:
                    rel_type = RelationshipType.MENTIONS
                
                rel = KGRelationship(
                    source=doc_node.id, 
                    target=node.id, 
                    type=rel_type,
                    metadata={"context": f"Referenced in {file_id}"}
                )
                kg_fragment.add_relationship(rel)

        return kg_fragment 