import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from typing import List, Tuple, Dict, Optional, Set
import ast

from helpers.base_parser import BaseParser
from helpers.data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType


class IssueCodeFinderParser(BaseParser):
    """
    A specialized parser that uses GraphCodeBERT to find potentially buggy functions
    based on issue descriptions.
    """

    # Common semantic word pairs to boost keyword matching (user‑defined heuristics)
    SEMANTIC_PAIRS = [
        ('user', 'get_user'), ('user', 'create_user'), ('user', 'find_user'),
        ('database', 'get_user'), ('database', 'store_data'), ('database', 'get_data'),
        ('find', 'get_user'), ('find', 'get_data'), ('find', 'search'),
        ('unable', 'not_found'), ('unable', 'missing'), ('unable', 'error'),
        ('always', 'always'), ('always', 'never'), ('always', 'fails')
    ]

    def __init__(self, model_name: str = "microsoft/graphcodebert-base"):
        """Initialize with GraphCodeBERT model for semantic search."""
        # Prioritize MPS for Apple Silicon, then CUDA, then CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Enable torch.compile optimizations if available (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception:
                pass

        # Cache for embeddings to avoid recomputation
        # Key: (hash(text), is_code) – using hash to keep keys short
        self.embedding_cache = {}

    def get_embedding(self, text: str, is_code: bool = False) -> np.ndarray:
        """
        Get embeddings for text using GraphCodeBERT with caching.
        Returns a normalized numpy array of shape (embedding_dim,).
        """
        # Use hash of the text as cache key (fast, small; collisions possible but unlikely)
        cache_key = (hash(text), is_code)
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]

        try:
            # GraphCodeBERT uses special tokens for code; for natural language use default tokenization
            if is_code:
                inputs = self.tokenizer.encode_plus(
                    text,
                    add_special_tokens=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True
                ).to(self.device)
            else:
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True
                ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use the [CLS] token embedding as the text representation
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            # Normalize to unit length for cosine similarity
            embedding = normalize(embeddings)[0]

            # Cache the result (limit cache size to prevent memory bloat)
            if len(self.embedding_cache) < 1000:
                self.embedding_cache[cache_key] = embedding

            return embedding
        except Exception as e:
            print(f"Error generating embedding: {str(e)}")
            return None

    def compute_similarity(self, issue_embedding: np.ndarray, code_embedding: np.ndarray) -> float:
        """Compute cosine similarity between two normalized embeddings."""
        return float(np.dot(issue_embedding, code_embedding))

    def get_function_implementation(self, node: KGNode, base_dir: str) -> str:
        """
        Extract the exact source code of a function given its KGNode.
        Returns an empty string if the function cannot be found.
        """
        file_path = node.metadata.get('file')
        if not file_path:
            return ""

        # Resolve the absolute path (try relative to base_dir, then cwd, then absolute)
        if Path(file_path).is_absolute():
            full_path = file_path
        else:
            # Try relative to base_dir
            full_path = str(Path(base_dir) / file_path)
            if not Path(full_path).exists():
                # Try relative to current working directory
                full_path = str(Path(file_path))
                if not Path(full_path).exists():
                    # Try absolute resolution
                    full_path = str(Path(file_path).resolve())

        if not Path(full_path).exists():
            return ""

        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                source = f.read()
                tree = ast.parse(source)

            # Parse the unique function ID (format: "file:ClassName.method" or "file:function")
            func_id = node.id
            if ':' in func_id:
                path_part, name_part = func_id.rsplit(':', 1)
                class_name = None
            else:
                parts = func_id.split('.')
                class_name = parts[0] if len(parts) > 1 else None
                name_part = '.'.join(parts[1:]) if len(parts) > 1 else parts[0]

            target_func_name_parts = name_part.split('.')

            # AST visitor to locate the exact function node
            class FunctionFinder(ast.NodeVisitor):
                def __init__(self):
                    self.found_node = None
                    self.parent_class_node = None
                    self.parent_func_stack = []

                def visit_ClassDef(self, node):
                    if class_name and node.name == class_name:
                        self.parent_class_node = node
                        self.generic_visit(node)  # only visit children inside this class
                    elif not class_name:
                        self.generic_visit(node)

                def visit_FunctionDef(self, node):
                    current_path_parts = self.parent_func_stack + [node.name]
                    if current_path_parts == target_func_name_parts:
                        if class_name:
                            if self.parent_class_node:
                                self.found_node = node
                                return
                        else:
                            self.found_node = node
                            return
                    # Recurse into nested functions
                    self.parent_func_stack.append(node.name)
                    self.generic_visit(node)
                    self.parent_func_stack.pop()

            finder = FunctionFinder()
            finder.visit(tree)

            if finder.found_node:
                return ast.get_source_segment(source, finder.found_node)
            return ""
        except Exception:
            return ""

    def get_contextual_embedding(
            self,
            node: KGNode,
            kg: KnowledgeGraph,
            base_dir: str,
            main_implementation: str,
            impl_cache: Dict[str, str],
            visited_nodes: Optional[Set[str]] = None
    ) -> np.ndarray:
        """
        Build a contextual embedding for a function by combining its own implementation
        with signatures of directly called/calling functions. Uses the provided
        implementation cache to avoid re‑reading files.
        """
        if visited_nodes is None:
            visited_nodes = set()
        if node.id in visited_nodes:
            return None
        visited_nodes.add(node.id)

        # Collect signatures of directly related functions (max 5 to keep context concise)
        related_sigs = []
        for rel in kg.edges:
            if rel.type != RelationshipType.CALLS:
                continue
            if rel.source == node.id:
                # This function calls another
                called_node = kg.nodes.get(rel.target)
                if called_node and called_node.id not in visited_nodes:
                    impl = impl_cache.get(called_node.id)
                    if impl:
                        sig = impl.split('\n')[0] if '\n' in impl else impl
                        related_sigs.append(f"Calls: {sig}")
            elif rel.target == node.id:
                # This function is called by another
                caller_node = kg.nodes.get(rel.source)
                if caller_node and caller_node.id not in visited_nodes:
                    impl = impl_cache.get(caller_node.id)
                    if impl:
                        sig = impl.split('\n')[0] if '\n' in impl else impl
                        related_sigs.append(f"Called by: {sig}")

        # Combine main implementation with related signatures
        contextual_code = main_implementation + "\n" + "\n".join(related_sigs[:5])
        return self.get_embedding(contextual_code, is_code=True)

    def compute_keyword_similarity(
            self,
            issue_description: str,
            func_node: KGNode,
            implementation: str
    ) -> float:
        """
        Fallback keyword‑based similarity using exact, partial, and semantic word matches.
        """
        issue_lower = issue_description.lower()
        func_name_lower = func_node.label.lower()
        func_text = func_name_lower + " " + implementation.lower()

        # Extract meaningful keywords from the issue (words longer than 2 chars)
        issue_keywords = [w for w in issue_lower.split() if len(w) > 2]
        if not issue_keywords:
            return 0.0

        exact_matches = sum(1 for kw in issue_keywords if kw in func_text)
        partial_matches = sum(1 for kw in issue_keywords if any(kw in word for word in func_text.split()))

        # Semantic matches based on predefined pairs
        semantic_matches = 0
        for issue_word, func_word in self.SEMANTIC_PAIRS:
            if issue_word in issue_lower and func_word in func_text:
                semantic_matches += 1

        # Weighted combination: exact matches count most, semantic next, partial least
        score = (exact_matches * 1.0 + partial_matches * 0.5 + semantic_matches * 0.8) / len(issue_keywords)
        return min(1.0, score)

    def compute_graph_enhanced_similarity(
            self,
            issue_embedding: np.ndarray,
            issue_description: str,
            func_node: KGNode,
            kg: KnowledgeGraph,
            base_dir: str,
            implementation: str,
            impl_cache: Dict[str, str]
    ) -> float:
        """
        Combine keyword similarity with contextual embedding similarity,
        then add a small boost for being well‑connected in the call graph.
        """
        # Keyword similarity (always computed, works without embeddings)
        keyword_sim = self.compute_keyword_similarity(issue_description, func_node, implementation)

        # Contextual embedding similarity (may be None if embedding fails)
        contextual_emb = self.get_contextual_embedding(
            func_node, kg, base_dir, implementation, impl_cache
        )
        if contextual_emb is None:
            base_sim = 0.0
        else:
            base_sim = self.compute_similarity(issue_embedding, contextual_emb)

        # Combine: if keyword similarity is already decent, rely on it more
        if keyword_sim > 0.3:
            combined = max(keyword_sim, base_sim * 0.7)
        else:
            combined = base_sim * 0.8

        # Small boost based on number of direct call connections (max +0.1)
        direct_connections = 0
        for rel in kg.edges:
            if rel.type == RelationshipType.CALLS:
                if rel.source == func_node.id or rel.target == func_node.id:
                    direct_connections += 1
        boost = min(0.1, direct_connections * 0.02)

        return min(1.0, combined + boost)

    def clean_issue_description(self, issue_description: str) -> str:
        """
        Remove common machine‑learning warning lines that may appear in pasted logs.
        Returns the cleaned description; if everything is removed, returns the original.
        """
        lines = issue_description.split('\n')
        cleaned_lines = []
        skip_patterns = [
            'some weights of', 'not initialized from the model checkpoint',
            'you should probably train', 'huggingface/tokenizers',
            'current process just got forked', 'disabling parallelism',
            'environment variable tokenizers_parallelism', 'torch/_inductor',
            'torch.compile for metal', 'early prototype', 'not enough sms',
            'max_autotune_gemm', 'record_context_cpp', 'non-linux non-x86_64',
            'userwarning:', 'warning:', 'to disable this warning', 'avoid using',
            'explicitly set', 'torch/_dynamo', 'not support on non-linux',
            'triggered internally', 'return node.target', 'w1014',
            'venv/lib/python', 'site-packages', '_warn_prototype()',
            'venv/lib/python3.13/site-packages', 'torch/_dynamo/utils.py',
            'record_context_cpp is not support', 'triggered internally at',
            'return node.target(*args, **kwargs)'
        ]

        for line in lines:
            line_lower = line.lower().strip()
            if not line_lower:
                continue
            if any(pattern in line_lower for pattern in skip_patterns):
                continue
            cleaned_lines.append(line)

        result = '\n'.join(cleaned_lines).strip()
        return result if result else issue_description

    def find_potentially_buggy_functions(
            self,
            issue_description: str,
            kg: KnowledgeGraph,
            base_dir: str,
            threshold: float = 0.2,
            max_results: int = 20
    ) -> List[Tuple[str, str, float, str]]:
        """
        Main entry point: given an issue description, returns a list of
        (function_id, function_name, similarity_score, implementation_snippet)
        for functions that may be related to the issue.
        """
        # 1. Clean the description
        cleaned_desc = self.clean_issue_description(issue_description)
        if not cleaned_desc:
            cleaned_desc = issue_description

        # 2. Compute issue embedding once
        issue_embedding = self.get_embedding(cleaned_desc, is_code=False)
        if issue_embedding is None:
            print("Failed to generate issue embedding.")
            return []

        # 3. Gather all function nodes
        function_nodes = [node for node in kg.nodes.values() if node.type == EntityType.FUNCTION]

        # 4. Build a cache of function implementations (reads files only once)
        impl_cache: Dict[str, str] = {}
        for node in function_nodes:
            impl = self.get_function_implementation(node, base_dir)
            if impl:
                impl_cache[node.id] = impl

        # 5. Compute similarity for each function (one pass)
        similarities = []  # list of (node, similarity)
        for node in function_nodes:
            if node.id not in impl_cache:
                continue
            sim = self.compute_graph_enhanced_similarity(
                issue_embedding,
                cleaned_desc,
                node,
                kg,
                base_dir,
                impl_cache[node.id],
                impl_cache
            )
            similarities.append((node, sim))

        # 6. Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)

        # 7. Filter by threshold (try the given threshold, fallback to 0.1 if none found)
        matches = []
        for node, sim in similarities:
            if sim > threshold and node.label != "__init__":
                matches.append((node.id, node.label, sim, impl_cache[node.id]))
                if len(matches) >= max_results:
                    break

        if not matches and threshold > 0.1:
            # Fallback to lower threshold
            for node, sim in similarities:
                if sim > 0.1 and node.label != "__init__":
                    matches.append((node.id, node.label, sim, impl_cache[node.id]))
                    if len(matches) >= max_results:
                        break

        # 8. (Optional) Print top 10 scores for debugging
        print(f"Top 10 similarity scores (threshold={threshold}):")
        for node, sim in similarities[:10]:
            print(f"  {node.label}: {sim:.3f}")
        print(f"Found {len(matches)} matches above threshold.")

        return matches

    def parse(self, file_path: str, existing_kg: KnowledgeGraph = None) -> KnowledgeGraph:
        """
        Parse an issue file and create semantic links (MAY_AFFECT) to potentially buggy functions.
        This is called by the main pipeline to extend the knowledge graph.
        """
        if not existing_kg:
            return KnowledgeGraph()

        kg_fragment = KnowledgeGraph()
        file_id = Path(file_path).stem
        base_dir = str(Path(file_path).resolve().parent.parent)

        with open(file_path, 'r') as f:
            content = f.read()

        # Add issue as a node
        issue_node = KGNode(
            id=file_id,
            label=file_id,
            type=EntityType.ISSUE,
            metadata={"path": file_path}
        )
        kg_fragment.add_node(issue_node)

        # Find related functions
        matches = self.find_potentially_buggy_functions(content, existing_kg, base_dir)

        # Create MAY_AFFECT relationships
        for func_id, _, similarity, _ in matches:
            rel = KGRelationship(
                source=issue_node.id,
                target=func_id,
                type=RelationshipType.MAY_AFFECT,
                metadata={"similarity": similarity}
            )
            kg_fragment.add_relationship(rel)

        return kg_fragment