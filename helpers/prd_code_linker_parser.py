import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from typing import List, Tuple
import re
import ast
import os

from helpers.base_parser import BaseParser
from helpers.data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType

class PRDCodeLinkerParser(BaseParser):
    """
    A specialized parser that uses CodeBERT to create semantic links between PRD content
    and code functions based on semantic similarity.
    """
    
    def __init__(self, model_name: str = "microsoft/codebert-base"):
        """Initialize the PRD-Code linker with CodeBERT model and tokenizer."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
    def split_prd_into_chunks(self, prd_text: str) -> List[str]:
        """Split PRD text into meaningful chunks using regex-based section splitting."""
        # Split on markdown headers and blank lines
        chunks = re.split(r'\n\s*\n|(?=#+\s)', prd_text)
        # Clean up chunks
        chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
        return chunks

    def get_embedding(self, text: str, is_code: bool = False) -> np.ndarray:
        """
        Get embeddings for text using CodeBERT.
        
        Args:
            text: The text to embed
            is_code: Whether the text is code (affects tokenization)
        
        Returns:
            numpy.ndarray: The embedding vector
        """
        try:
            # Truncate to model's max length
            inputs = self.tokenizer(text, 
                                  return_tensors="pt",
                                  truncation=True,
                                  max_length=512,
                                  padding=True).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use CLS token embedding as the text representation
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
            # Normalize the embeddings
            return normalize(embeddings)[0]
        except Exception as e:
            print(f"Error generating embedding: {str(e)}")
            return None

    def compute_similarities(self, prd_embeddings: np.ndarray, code_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between PRD chunks and code functions."""
        return np.dot(prd_embeddings, code_embeddings.T)

    def get_top_matches(self, similarities: np.ndarray, prd_chunks: List[str], code_nodes: List[KGNode], 
                       threshold: float = 0.5) -> List[Tuple[str, str, float]]:
        """
        Get the top matches between PRD chunks and code nodes based on similarity scores.
        
        Args:
            similarities: Similarity matrix between PRD chunks and code functions
            prd_chunks: List of PRD text chunks
            code_nodes: List of code nodes (functions)
            threshold: Minimum similarity score to consider a match
            
        Returns:
            List of tuples (prd_chunk, code_node_id, similarity_score)
        """
        matches = []
        for i, prd_chunk in enumerate(prd_chunks):
            for j, node in enumerate(code_nodes):
                similarity = similarities[i, j]
                if similarity > threshold:
                    matches.append((prd_chunk, node.id, float(similarity)))
        return matches

    def get_function_implementation(self, node: KGNode, base_dir: str) -> str:
        """
        Get the actual implementation of a function from its file.
        
        Args:
            node: The function node
            base_dir: Base directory to look for source files
            
        Returns:
            str: The function's implementation code
        """
        try:
            # Extract file path from node metadata
            file_path = node.metadata.get('file')
            if not file_path:
                print(f"Warning: No file path in metadata for node {node.id}")
                return ""
                
            # Handle both absolute and relative paths
            if os.path.isabs(file_path):
                full_path = file_path
            else:
                full_path = os.path.join(base_dir, file_path)
                
            if not os.path.exists(full_path):
                print(f"Warning: File not found: {full_path}")
                return ""
                
            with open(full_path, 'r') as f:
                source = f.read()
                tree = ast.parse(source)
                
            # Extract the function name and class name (if any) from node.id
            # Remove 'py:' prefix if present
            clean_id = node.id.replace('py:', '')
            
            # Handle both file-prefixed and class-prefixed IDs
            if ':' in clean_id:
                # File-prefixed ID (e.g., "utils.py:format_greeting")
                _, func_name = clean_id.split(':', 1)
                class_name = None
            else:
                # Class-prefixed ID (e.g., "DatabaseService.create_user")
                parts = clean_id.split('.')
                func_name = parts[-1]  # Last part is always the function name
                class_name = parts[-2] if len(parts) > 1 else None
            
            # Find the function in the AST
            class_node = None
            function_node = None
            
            class FunctionFinder(ast.NodeVisitor):
                def visit_ClassDef(self, node):
                    nonlocal class_node
                    if class_name and node.name == class_name:
                        class_node = node
                    self.generic_visit(node)
                        
                def visit_FunctionDef(self, node):
                    nonlocal function_node
                    if node.name == func_name:
                        # If we're looking for a method, check it's in the right class
                        if class_name:
                            if class_node and node in class_node.body:
                                function_node = node
                        else:
                            # For standalone functions
                            function_node = node
                    self.generic_visit(node)
                    
            finder = FunctionFinder()
            finder.visit(tree)
            
            if function_node:
                # Get the source code
                func_lines = []
                for line in source.splitlines()[function_node.lineno-1:function_node.end_lineno]:
                    # Skip decorators and empty lines
                    if not line.strip().startswith('@') and line.strip():
                        func_lines.append(line)
                return '\n'.join(func_lines)
            else:
                print(f"Warning: Function {func_name} not found in {full_path}")
                return ""
                
        except Exception as e:
            print(f"Error getting function implementation for {node.id}: {str(e)}")
            return ""

    def parse(self, file_path: str, existing_kg: KnowledgeGraph = None) -> KnowledgeGraph:
        """
        Parse a PRD file and create semantic links to code functions in the existing knowledge graph.
        """
        if not existing_kg:
            return KnowledgeGraph()
            
        kg_fragment = KnowledgeGraph()
        file_id = Path(file_path).stem
        
        # Use workspace root as base directory instead of PRD file's parent
        base_dir = str(Path(file_path).resolve().parent.parent)
        
        # Read PRD content
        with open(file_path, 'r') as f:
            content = f.read()
            
        # Add the PRD document as a node
        prd_node = KGNode(
            id=file_id,
            label=file_id,
            type=EntityType.PRD,
            metadata={"path": file_path}
        )
        kg_fragment.add_node(prd_node)
        
        # Get all function nodes from existing graph
        function_nodes = [
            node for node in existing_kg.nodes.values()
            if node.type == EntityType.FUNCTION
        ]
        
        if not function_nodes:
            return kg_fragment
            
        # Split PRD into chunks
        prd_chunks = self.split_prd_into_chunks(content)
        
        # Get embeddings using full function implementations
        prd_embeddings = np.vstack([
            self.get_embedding(chunk, is_code=False) 
            for chunk in prd_chunks
            if self.get_embedding(chunk, is_code=False) is not None
        ])
        
        # Get implementations and filter out non-implementation functions
        implementations_and_nodes = [
            (self.get_function_implementation(node, base_dir), node)
            for node in function_nodes
        ]
        valid_implementations = [
            (impl, node) for impl, node in implementations_and_nodes
            if impl.strip()  # Only keep non-empty implementations
        ]
        
        if not valid_implementations:
            return kg_fragment
            
        implementations, valid_nodes = zip(*valid_implementations)
        code_embeddings = np.vstack([
            self.get_embedding(impl, is_code=True)
            for impl in implementations
            if self.get_embedding(impl, is_code=True) is not None
        ])
        
        # Compute similarities and get matches
        similarities = self.compute_similarities(prd_embeddings, code_embeddings)
        matches = self.get_top_matches(similarities, prd_chunks, valid_nodes)
        
        # Create semantic relationships for matches
        for prd_chunk, code_node_id, similarity in matches:
            rel = KGRelationship(
                source=prd_node.id,
                target=code_node_id,
                type=RelationshipType.LINKED_TO,
                metadata={
                    "similarity": similarity,
                    "prd_chunk": prd_chunk
                }
            )
            kg_fragment.add_relationship(rel)
            
        return kg_fragment 