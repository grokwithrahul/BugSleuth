from abc import ABC, abstractmethod
from helpers.data_models import KnowledgeGraph

class BaseParser(ABC):
    """Abstract base class for all document helpers."""

    @abstractmethod
    def parse(self, file_path: str, existing_kg: KnowledgeGraph = None) -> KnowledgeGraph:
        """
        Parses a single file and returns a knowledge graph fragment.

        Args:
            file_path: The path to the file to parse.
            existing_kg: The knowledge graph built so far. Can be used
                         by helpers to link to existing entities.

        Returns:
            A KnowledgeGraph object containing nodes and relationships
            extracted from the file.
        """
        pass 