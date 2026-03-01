import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set
import hashlib
from datetime import datetime

from .data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType

class CacheManager:
    """Manages caching of knowledge graphs and tracks file modifications."""
    
    def __init__(self, cache_dir: str = ".kg_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Load or create the file hash cache
        self.hash_cache_file = self.cache_dir / "file_hashes.json"
        self.file_hashes = self._load_hash_cache()
        
    def _compute_file_hash(self, file_path: str) -> str:
        """Compute SHA-256 hash of a file's contents."""
        with open(file_path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
            
    def _load_hash_cache(self) -> Dict[str, Dict]:
        """Load the file hash cache from disk."""
        if self.hash_cache_file.exists():
            with open(self.hash_cache_file, 'r') as f:
                return json.load(f)
        return {}
        
    def _save_hash_cache(self):
        """Save the file hash cache to disk."""
        with open(self.hash_cache_file, 'w') as f:
            json.dump(self.file_hashes, f, indent=2)
            
    def _serialize_kg(self, kg: KnowledgeGraph) -> Dict:
        """Serialize a knowledge graph to a dictionary."""
        return {
            "nodes": [
                {
                    "id": node.id,
                    "label": node.label,
                    "type": node.type.name,
                    "metadata": node.metadata
                }
                for node in kg.nodes.values()
            ],
            "relationships": [
                {
                    "source": rel.source,
                    "target": rel.target,
                    "type": rel.type.name,
                    "metadata": rel.metadata
                }
                for rel in kg.edges
            ]
        }
        
    def _deserialize_kg(self, data: Dict) -> KnowledgeGraph:
        """Deserialize a knowledge graph from a dictionary."""
        kg = KnowledgeGraph()
        
        # Recreate nodes
        for node_data in data["nodes"]:
            node = KGNode(
                id=node_data["id"],
                label=node_data["label"],
                type=EntityType[node_data["type"]],
                metadata=node_data["metadata"]
            )
            kg.add_node(node)
            
        # Recreate relationships
        for rel_data in data["relationships"]:
            rel = KGRelationship(
                source=rel_data["source"],
                target=rel_data["target"],
                type=RelationshipType[rel_data["type"]],
                metadata=rel_data["metadata"]
            )
            kg.add_relationship(rel)
            
        return kg
        
    def get_modified_files(self, files: List[str]) -> Set[str]:
        """
        Check which files have been modified since last cache.
        
        Args:
            files: List of file paths to check
            
        Returns:
            Set of file paths that need to be re-parsed
        """
        modified_files = set()
        current_time = datetime.now().isoformat()
        
        for file_path in files:
            try:
                current_hash = self._compute_file_hash(file_path)
                file_info = self.file_hashes.get(file_path, {})
                
                if file_path not in self.file_hashes or file_info.get("hash") != current_hash:
                    modified_files.add(file_path)
                    # Update hash cache
                    self.file_hashes[file_path] = {
                        "hash": current_hash,
                        "last_modified": current_time
                    }
            except Exception as e:
                # print(f"Warning: Could not check {file_path}: {str(e)}")
                modified_files.add(file_path)
                
        # Save updated hashes
        self._save_hash_cache()
        return modified_files
        
    def save_knowledge_graph(self, kg: KnowledgeGraph, name: str = "main"):
        """
        Save a knowledge graph to cache.
        
        Args:
            kg: The knowledge graph to save
            name: Name of the cache file (without extension)
        """
        cache_file = self.cache_dir / f"{name}.json"
        data = self._serialize_kg(kg)
        
        with open(cache_file, 'w') as f:
            json.dump(data, f, indent=2)
            
    def load_knowledge_graph(self, name: str = "main") -> Optional[KnowledgeGraph]:
        """
        Load a knowledge graph from cache.
        
        Args:
            name: Name of the cache file (without extension)
            
        Returns:
            The loaded knowledge graph, or None if cache doesn't exist
        """
        cache_file = self.cache_dir / f"{name}.json"
        
        if not cache_file.exists():
            return None
            
        with open(cache_file, 'r') as f:
            data = json.load(f)
            
        return self._deserialize_kg(data)
        
    def clear_cache(self):
        """Clear all cached data."""
        if self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.json"):
                cache_file.unlink()
            self.file_hashes = {} 