import re
from pathlib import Path
from helpers.data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType
from helpers.base_parser import BaseParser

class TextParser(BaseParser):
    """Parses plain text documents and links them to existing entities."""

    def parse(self, file_path: str, existing_kg: KnowledgeGraph) -> KnowledgeGraph:
        """
        Scans a text file for mentions of existing entity labels and creates
        'MENTIONS' relationships from the document to those entities.
        """
        kg_fragment = KnowledgeGraph()
        file_id = Path(file_path).stem
        
        with open(file_path, 'r') as f:
            content = f.read()

        # Add the document itself as a node. We'll assume it's a PRD.
        doc_node = KGNode(id=file_id, label=file_id, type=EntityType.PRD, metadata={"path": file_path})
        kg_fragment.add_node(doc_node)

        if not existing_kg:
            return kg_fragment

        # Link to existing nodes from the code KG
        for node in existing_kg.nodes.values():
            # Search for the node's label as a whole word to avoid partial matches
            if re.search(r'\b' + re.escape(node.label) + r'\b', content, re.IGNORECASE):
                rel = KGRelationship(
                    source=doc_node.id, 
                    target=node.id, 
                    type=RelationshipType.MENTIONS,
                    metadata={"context": f"Mentioned in {file_id}"}
                )
                kg_fragment.add_relationship(rel)

        return kg_fragment 