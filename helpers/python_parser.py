import ast
import os
from typing import List, Dict, Set, Optional
import warnings

# Suppress syntax warnings about escape sequences
warnings.filterwarnings("ignore", category=SyntaxWarning)

from helpers.base_parser import BaseParser
from helpers.data_models import KnowledgeGraph, KGNode, KGRelationship, EntityType, RelationshipType

# --- Blacklist for common built-in functions to ignore ---
PYTHON_BUILTINS = {
    'print', 'len', 'str', 'int', 'float', 'bool', 'list', 'dict', 'set', 'tuple',
    'range', 'open', 'hasattr', 'getattr', 'setattr', 'isinstance', 'issubclass',
    'super', 'abs', 'max', 'min', 'sum', 'round', 'any', 'all', 'chr', 'ord',
    'dir', 'help', 'input', 'next', 'iter', 'eval', 'exec', 'exit', 'quit',
    '__import__', 'NotImplementedError', 'ValueError', 'TypeError', 'Exception'
}


def get_full_function_id(file_id: str, function_name: str, class_path: Optional[List[str]] = None,
                         parent_funcs: Optional[List[str]] = None) -> str:
    """
    Generate a globally unique and consistent ID for a function.

    Format: <file_id>:<class_path_prefix><function_path>

    - file_id: relative path to the file (e.g., 'module/submodule.py')
    - class_path_prefix: dot-separated list of containing classes (if any)
    - function_path: dot-separated list of containing functions + the function name

    Examples:
        Top-level function: 'module/file.py:func'
        Method in class: 'module/file.py:ClassName.method'
        Nested function inside another: 'module/file.py:outer.inner'
        Method inside nested class: 'module/file.py:Outer.Inner.method'
    """
    parts = []
    if class_path:
        parts.extend(class_path)
    if parent_funcs:
        parts.extend(parent_funcs)
    parts.append(function_name)

    # Join with dots to form the hierarchical path after the colon
    hierarchical = '.'.join(parts)
    return f"{file_id}:{hierarchical}"


def resolve_import_to_file(module_name: str, current_file_dir: str, all_files: List[str]) -> Optional[str]:
    """
    Attempt to resolve an imported module name to a file path from the all_files list.

    Handles:
        - Absolute imports (e.g., 'package.module')
        - Relative imports (e.g., '.module', '..module')
        - Packages (directories with __init__.py)

    Returns the file path if found, otherwise None.
    """
    # Normalise path separators
    all_files_norm = {os.path.normpath(f) for f in all_files}

    # Split module into components
    parts = module_name.split('.')
    # Check if it's a relative import (starts with dots)
    rel_level = 0
    while parts and parts[0] == '':
        rel_level += 1
        parts.pop(0)

    if rel_level > 0:
        # Relative import: start from current directory and go up rel_level-1 times
        base_dir = current_file_dir
        for _ in range(rel_level - 1):
            base_dir = os.path.dirname(base_dir)
        # Now join remaining parts to form potential path
        candidate_path = os.path.join(base_dir, *parts)
    else:
        # Absolute import: treat as package.module
        # Try to find a matching file in all_files
        candidate_path = os.path.join(*parts)

    # Possible file names: <last_part>.py or <last_part>/__init__.py
    # First, try as a file: candidate_path.py
    py_file = candidate_path + '.py'
    if py_file in all_files_norm:
        return py_file

    # Next, try as a package: candidate_path/__init__.py
    init_file = os.path.join(candidate_path, '__init__.py')
    if init_file in all_files_norm:
        return init_file

    # Finally, try as a module inside a package: maybe we need to consider that
    # the import might be of the form `from package import module`, where module is a file.
    # That case is handled above because the full module path includes the last part.
    # If not found, return None.
    return None


class CodeVisitor(ast.NodeVisitor):
    """
    An AST visitor that builds a knowledge graph from Python code.
    It identifies classes, functions, and the calls between them.
    """
    def __init__(self, file_id: str, all_known_functions: Dict[str, str],
                 source_code: str, import_map: Dict[str, str]):
        """
        all_known_functions: mapping from simple function name to full ID
        import_map: mapping from module name (as used in import statements) to resolved file path
        """
        self.kg = KnowledgeGraph()
        self.file_id = file_id
        self.all_known_functions = all_known_functions
        self.import_map = import_map
        self.source_code = source_code

        # Track current scope
        self.class_stack = []      # names of nested classes
        self.function_stack = []   # names of nested functions (for ID generation)
        self.current_function_id = None   # ID of the function currently being visited (for call edges)

        # Add the file itself as a node
        file_node = KGNode(id=file_id, label=file_id, type=EntityType.CODE_FILE,
                           metadata={"path": file_id})
        self.kg.add_node(file_node)

    def get_current_class_path(self) -> List[str]:
        """Return a copy of the current class stack."""
        return self.class_stack.copy()

    def get_current_function_path(self) -> List[str]:
        """Return a copy of the current function stack (for nested functions)."""
        return self.function_stack.copy()

    def visit_ClassDef(self, node: ast.ClassDef):
        # Enter class
        self.class_stack.append(node.name)

        # Build class ID (file:path.to.class)
        class_path = '.'.join(self.class_stack)
        class_id = f"{self.file_id}:{class_path}"

        # Determine parent container (file or outer class)
        if len(self.class_stack) > 1:
            parent_path = '.'.join(self.class_stack[:-1])
            parent_id = f"{self.file_id}:{parent_path}"
        else:
            parent_id = self.file_id

        # Add class node
        class_node = KGNode(
            id=class_id,
            label=class_path,
            type=EntityType.SERVICE,  # as per existing convention
            metadata={
                "file": self.file_id,
                "lineno": node.lineno,
                "end_lineno": node.end_lineno,
                "is_nested": len(self.class_stack) > 1,
                "parent_class": '.'.join(self.class_stack[:-1]) if len(self.class_stack) > 1 else None
            }
        )
        self.kg.add_node(class_node)

        # Add CONTAINS relationship from parent to this class
        rel = KGRelationship(source=parent_id, target=class_id, type=RelationshipType.CONTAINS)
        self.kg.add_relationship(rel)

        # Visit children
        self.generic_visit(node)

        # Exit class
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Enter function (for nested functions)
        self.function_stack.append(node.name)

        # Build full function ID using current context
        func_id = get_full_function_id(
            self.file_id,
            node.name,
            class_path=self.get_current_class_path(),
            parent_funcs=self.get_current_function_path()[:-1]  # exclude current
        )

        # Extract signature (first line of function definition)
        try:
            full_def_source = ast.get_source_segment(self.source_code, node)
            signature = full_def_source.splitlines()[0].strip()
        except Exception:
            signature = f"def {node.name}(...)"

        # Determine if this is an instance method (first parameter named 'self')
        args = node.args.args
        is_instance_method = bool(args and args[0].arg == 'self')

        # Add function node
        func_node = KGNode(
            id=func_id,
            label=node.name,
            type=EntityType.FUNCTION,
            metadata={
                "file": self.file_id,
                "signature": signature,
                "lineno": node.lineno,
                "end_lineno": node.end_lineno,
                "decorators": [d.id for d in node.decorator_list if isinstance(d, ast.Name)],
                "is_instance_method": is_instance_method,
                "class_path": '.'.join(self.class_stack) if self.class_stack else None,
                "function_path": '.'.join(self.function_stack[:-1]) if len(self.function_stack) > 1 else None
            }
        )
        self.kg.add_node(func_node)

        # Determine container (file, class, or outer function)
        if self.class_stack:
            container_path = '.'.join(self.class_stack)
            container_id = f"{self.file_id}:{container_path}"
        elif len(self.function_stack) > 1:
            # Contained in an outer function (not a class)
            outer_func_path = '.'.join(self.function_stack[:-1])
            container_id = f"{self.file_id}:{outer_func_path}"
        else:
            container_id = self.file_id

        rel = KGRelationship(source=container_id, target=func_id, type=RelationshipType.CONTAINS)
        self.kg.add_relationship(rel)

        # Set current function for call detection
        old_current = self.current_function_id
        self.current_function_id = func_id

        # Visit body
        self.generic_visit(node)

        # Restore previous function
        self.current_function_id = old_current
        self.function_stack.pop()

    def visit_Call(self, node: ast.Call):
        if not self.current_function_id:
            self.generic_visit(node)
            return

        caller_id = self.current_function_id
        callee_id = None

        # Attempt to resolve the callee's full ID
        callee_id = self._resolve_callee(node)

        if callee_id and callee_id != caller_id and callee_id not in self._get_builtin_ids():
            rel = KGRelationship(source=caller_id, target=callee_id, type=RelationshipType.CALLS)
            self.kg.add_relationship(rel)

        self.generic_visit(node)

    def _resolve_callee(self, node: ast.Call) -> Optional[str]:
        """
        Heuristic to resolve a call node to a function ID.
        Returns the full ID if found, else None.
        """
        # Case 1: Simple function call (e.g., func())
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            # Look up in known functions (by simple name) – may be ambiguous
            return self.all_known_functions.get(func_name)

        # Case 2: Attribute call (e.g., obj.method() or Class.method())
        if isinstance(node.func, ast.Attribute):
            method_name = node.func.attr

            # 2a: Instance method call via 'self' (e.g., self.method())
            if isinstance(node.func.value, ast.Name) and node.func.value.id == 'self' and self.class_stack:
                # Method of current class: build expected ID
                class_path = '.'.join(self.class_stack)
                expected_id = f"{self.file_id}:{class_path}.{method_name}"
                if expected_id in self.all_known_functions.values():
                    return expected_id

            # 2b: Class method call (Class.method()) or static method
            if isinstance(node.func.value, ast.Name):
                class_or_obj_name = node.func.value.id
                # Look for a class with that name in the current file or imports
                # We'll search the all_known_functions for IDs that end with .method_name and have class_or_obj_name as part of the path
                # This is expensive but okay for moderate graph sizes.
                for full_id in self.all_known_functions.values():
                    # full_id format: file:path.to.func
                    if ':' not in full_id:
                        continue
                    after_colon = full_id.split(':', 1)[1]
                    parts = after_colon.split('.')
                    if len(parts) >= 2 and parts[-1] == method_name:
                        # Check if the class_or_obj_name matches the last part before method
                        # or is part of the path (e.g., for nested classes)
                        if class_or_obj_name in parts[:-1]:
                            return full_id

            # 2c: Chained attribute (e.g., obj.attr.method()) – not handled currently
            # Could be extended, but for now we skip.

        # Case 3: Could be a method on an imported module (e.g., module.func())
        # This is partially covered by the attribute case where the value is a Name that refers to an imported module.
        # We have import_map to map module names to files, but we'd need to know all functions in that file.
        # Since we have all_known_functions indexed by simple name, we could attempt to map the module to its file
        # and then look for a function named method_name in that file's known functions.
        # For simplicity, we skip this now; the simple name lookup might catch it if the function name is unique.

        return None

    def _get_builtin_ids(self) -> Set[str]:
        """Return a set of IDs that correspond to built‑in functions (to avoid creating edges to them)."""
        # Built‑ins are not in all_known_functions, so we don't need to filter by ID;
        # but we can return an empty set because we already skip if callee_id is None.
        # However, if a built‑in name accidentally appears in all_known_functions (unlikely), we can filter.
        builtin_ids = set()
        for name, full_id in self.all_known_functions.items():
            if name in PYTHON_BUILTINS:
                builtin_ids.add(full_id)
        return builtin_ids


class PythonParser(BaseParser):
    """Parses Python source code files using an AST Visitor."""

    def __init__(self):
        self._function_cache = {}      # global mapping: simple name -> full ID (across scanned files)
        self._scanned_files = set()    # files that have been scanned and cached
        self._import_cache = {}        # cache for import resolution results per file

    def _scan_file_for_functions(self, file_path: str) -> Dict[str, str]:
        """
        Scan a single file and return a mapping from simple function name to full ID.
        This is used to build the global function cache.
        """
        file_id = os.path.relpath(file_path)
        known_functions = {}

        class FunctionScanner(ast.NodeVisitor):
            def __init__(self, file_id):
                self.file_id = file_id
                self.class_stack = []
                self.function_stack = []

            def visit_ClassDef(self, node):
                self.class_stack.append(node.name)
                self.generic_visit(node)
                self.class_stack.pop()

            def visit_FunctionDef(self, node):
                # Generate full ID using current context
                full_id = get_full_function_id(
                    self.file_id,
                    node.name,
                    class_path=self.class_stack,
                    parent_funcs=self.function_stack
                )
                # Store under simple name (could have collisions, but later we prefer more precise resolution)
                known_functions[node.name] = full_id
                # Handle nested functions
                self.function_stack.append(node.name)
                self.generic_visit(node)
                self.function_stack.pop()

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            tree = ast.parse(content)
            scanner = FunctionScanner(file_id)
            scanner.visit(tree)
        except Exception as e:
            # Optionally log, but keep going
            pass

        return known_functions

    def _resolve_imports_in_file(self, file_path: str, all_files: List[str]) -> Dict[str, str]:
        """
        Parse a file, extract import statements, and return a mapping from module name (as used in import)
        to resolved file path. Uses caching to avoid re‑parsing.
        """
        if file_path in self._import_cache:
            return self._import_cache[file_path]

        import_map = {}
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            tree = ast.parse(content)

            current_dir = os.path.dirname(file_path)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        module_name = alias.name
                        resolved = resolve_import_to_file(module_name, current_dir, all_files)
                        if resolved:
                            import_map[module_name] = resolved
                elif isinstance(node, ast.ImportFrom):
                    module_name = node.module or ''
                    # For relative imports, node.level indicates number of dots
                    if node.level > 0:
                        # Build relative module string with leading dots
                        rel_module = '.' * node.level + module_name
                        resolved = resolve_import_to_file(rel_module, current_dir, all_files)
                        if resolved:
                            # Store under the base module name (without dots) for simplicity?
                            # We'll store under the full relative string as key, but lookups will use the actual imported name.
                            import_map[rel_module] = resolved
                    else:
                        # Absolute from-import
                        resolved = resolve_import_to_file(module_name, current_dir, all_files)
                        if resolved:
                            import_map[module_name] = resolved
        except Exception:
            pass

        self._import_cache[file_path] = import_map
        return import_map

    def _pre_scan_for_file(self, file_path: str, all_files: List[str]) -> Dict[str, str]:
        """
        Ensure that the function cache contains entries for the given file and its (resolved) imports.
        Returns the combined function mapping (simple name -> full ID) for this file's context.
        """
        # Determine which files need to be scanned: current file + imported files
        files_to_scan = {file_path}

        # Resolve imports
        import_map = self._resolve_imports_in_file(file_path, all_files)
        for imported_file in import_map.values():
            files_to_scan.add(imported_file)

        # Scan any files not already in cache
        new_files = files_to_scan - self._scanned_files
        for fpath in new_files:
            self._function_cache.update(self._scan_file_for_functions(fpath))
            self._scanned_files.add(fpath)

        return self._function_cache

    def parse(self, file_path: str, all_files: List[str]) -> KnowledgeGraph:
        """
        Parse a Python file and return a knowledge graph fragment.
        The fragment includes nodes for the file, classes, functions, and edges (CONTAINS, CALLS).
        """
        file_id = os.path.relpath(file_path)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            tree = ast.parse(content)
        except Exception as e:
            print(f"Error reading/parsing {file_path}: {e}")
            return KnowledgeGraph()

        # Ensure function cache is up‑to‑date for this file and its imports
        all_known_functions = self._pre_scan_for_file(file_path, all_files)

        # Resolve imports again to get import_map (cached, so fast)
        import_map = self._resolve_imports_in_file(file_path, all_files)

        # Create visitor and traverse AST
        visitor = CodeVisitor(file_id, all_known_functions, content, import_map)
        visitor.visit(tree)

        return visitor.kg