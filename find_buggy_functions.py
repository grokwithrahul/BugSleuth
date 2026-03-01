#!/usr/bin/env python3

import sys
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

from helpers.python_parser import PythonParser
from helpers.issue_code_finder_parser import IssueCodeFinderParser
from helpers.data_models import KnowledgeGraph
from helpers.cache_manager import CacheManager

def find_python_files(directory: str) -> List[str]:
    """Find all Python files in the given directory."""
    return [str(p) for p in Path(directory).rglob('*.py')]

def build_code_knowledge_graph(python_files: List[str], cache_manager: CacheManager) -> KnowledgeGraph:
    """
    Build a knowledge graph from Python source files, using cache when possible.
    Only parses modified files and merges with cached graph.
    """
    # Try to load cached graph
    kg = cache_manager.load_knowledge_graph()
    if kg is None:
        kg = KnowledgeGraph()
        modified_files = set(python_files)  # Parse all files
    else:
        print("Found cached knowledge graph.")
        # Only get files that have been modified
        modified_files = cache_manager.get_modified_files(python_files)
        
    if modified_files:
        # print(f"\nProcessing {len(modified_files)} modified files...")
        parser = PythonParser()
        
        # Add progress bar for file processing
        for file_path in tqdm(modified_files, desc="Parsing files", unit="file"):
            fragment = parser.parse(file_path, all_files=python_files)
            kg.merge(fragment)
            
        # Save updated graph
        cache_manager.save_knowledge_graph(kg)
    else:
        # print("No files have been modified since last run.")
        pass
    
    return kg

def find_buggy_functions(issue_description: str, kg: KnowledgeGraph, base_dir: str) -> List[Tuple[str, str, float, str]]:
    """Find potentially buggy functions based on issue description."""
    
    # Filter knowledge graph to only include functions from the specified directory
    filtered_kg = KnowledgeGraph()
    
    # Normalize the base directory path
    base_dir_normalized = Path(base_dir).as_posix()
    if not base_dir_normalized.endswith('/'):
        base_dir_normalized += '/'
    
    # print(f"Filtering for directory: {base_dir_normalized}")
    
    # Add only nodes that are in the specified directory
    for node in kg.nodes.values():
        if 'file' in node.metadata:
            file_path = node.metadata['file']
            # Normalize the file path
            file_path_normalized = Path(file_path).as_posix()
            
            # Check if file is within the base directory (using normalized paths)
            if file_path_normalized.startswith(base_dir_normalized):
                filtered_kg.add_node(node)
                # print(f"Including: {file_path_normalized}")
    
    # Add relationships that connect nodes in our filtered set
    for rel in kg.edges:
        if rel.source in filtered_kg.nodes and rel.target in filtered_kg.nodes:
            filtered_kg.add_relationship(rel)
    
    # print(f"Filtered to {len(filtered_kg.nodes)} nodes from directory: {base_dir}")
    function_count = len([n for n in filtered_kg.nodes.values() if n.type.value == "Function"])
    # print(f"Found {function_count} functions in specified directory")
    
    if function_count == 0:
        print("No functions found in the specified directory. Available directories:")
        unique_dirs = set()
        for node in kg.nodes.values():
            if 'file' in node.metadata:
                dir_path = str(Path(node.metadata['file']).parent)
                unique_dirs.add(dir_path)
        for dir_path in sorted(unique_dirs):
            print(f"  - {dir_path}")
        return []
    
    parser = IssueCodeFinderParser()
    matches = parser.find_potentially_buggy_functions(issue_description, filtered_kg, base_dir)
    
    # Add line numbers to each match
    formatted_matches = []
    for func_id, func_name, similarity, implementation in matches:
        # Find the function node to get line numbers
        func_node = None
        for node in filtered_kg.nodes.values():
            if node.id == func_id:
                func_node = node
                break
        
        if func_node and 'lineno' in func_node.metadata:
            line_info = f"{func_node.metadata['file']}:{func_node.metadata['lineno']}-{func_node.metadata['end_lineno']}"
            formatted_matches.append((func_id, func_name, similarity, line_info))
        else:
            formatted_matches.append((func_id, func_name, similarity, func_id))
    
    return formatted_matches

def format_results(matches: List[Tuple[str, str, float, str]]) -> str:
    """Format the results in a readable way, showing only top 5 functions with their locations."""
    if not matches:
        return "No potentially buggy functions found."
    
    # Sort by similarity score in descending order and take top 5
    matches = sorted(matches, key=lambda x: x[2], reverse=True)[:5]
        
    output = []
    for func_id, func_name, similarity, location in matches:
        output.append(f"\nFunction: {func_name}")
        output.append(f"Location: {location}")
        output.append(f"Similarity Score: {similarity:.2f}")
    
    return "\n".join(output)

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 find_buggy_functions.py <code_directory> [issue_file] [--clear-cache]")
        print("If issue_file is not provided, reads from stdin.")
        sys.exit(1)
        
    code_dir = sys.argv[1]
    clear_cache = "--clear-cache" in sys.argv
    
    # Initialize cache manager
    cache_manager = CacheManager()
    if clear_cache:
        # print("Clearing cache...")
        cache_manager.clear_cache()
        # Also clear the old knowledge_graph.json if it exists
        old_cache = Path("knowledge_graph.json")
        if old_cache.exists():
            old_cache.unlink()
    
    # Build knowledge graph from code
    # print("Building code knowledge graph...")
    python_files = find_python_files(code_dir)
    kg = build_code_knowledge_graph(python_files, cache_manager)
    
    # Get issue description
    if len(sys.argv) > 2 and sys.argv[2] != "--clear-cache":
        issue_file = sys.argv[2]
        with open(issue_file, 'r') as f:
            issue_description = f.read()
    else:
        print("\nEnter issue description (press Ctrl+D when done):")
        issue_description = sys.stdin.read()
    
    # Find potentially buggy functions
    # print("\nAnalyzing issue...")
    matches = find_buggy_functions(issue_description, kg, code_dir)
    
    # Print results
    print("\nPotentially affected functions:")
    print(format_results(matches))

if __name__ == "__main__":
    main() 