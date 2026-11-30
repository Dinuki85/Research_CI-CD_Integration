"""
Repository Analyzer
===================
Scans a local or remote Git repository for Python functions, extracts each
function's source code, and prepares them for code smell analysis.

Supports:
  - Local repository scanning (path)
  - Remote repository cloning (Git URL)
  - AST-based function extraction with source code preservation
  - Function metadata (name, file, line numbers, decorators)
"""

import ast
import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Optional


def clone_repository(repo_url: str, target_dir: Optional[Path] = None) -> Path:
    """
    Clone a git repository to a local directory.

    Args:
        repo_url: Git repository URL (HTTPS or SSH).
        target_dir: Target directory. If None, creates a temp directory.

    Returns:
        Path to the cloned repository.
    """
    if target_dir is None:
        target_dir = Path(tempfile.mkdtemp(prefix="coderefactor-"))

    print(f"Cloning {repo_url} into {target_dir}...")

    result = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
        capture_output=True,
        text=True,
        timeout=300,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Failed to clone repository: {result.stderr}")

    return target_dir


def find_python_files(repo_path: Path) -> List[Path]:
    """
    Recursively find all Python files in a repository, excluding
    common non-source directories.

    Returns:
        List of paths to .py files.
    """
    excluded_dirs = {
        ".git", "__pycache__", "venv", ".venv", "env", ".env",
        "node_modules", "dist", "build", ".tox", ".eggs",
        "egg-info", ".mypy_cache", ".pytest_cache", ".coverage",
    }

    python_files = []
    for root, dirs, files in os.walk(str(repo_path)):
        # Modify dirs in-place to skip excluded directories
        dirs[:] = [d for d in dirs if d not in excluded_dirs and not d.startswith(".")]
        for f in files:
            if f.endswith(".py"):
                python_files.append(Path(root) / f)

    return sorted(python_files)


class FunctionExtractor(ast.NodeVisitor):
    """
    AST visitor that extracts top-level and nested function definitions
    with their source code ranges.
    """

    def __init__(self, source_code: str):
        self.source_code = source_code
        self.source_lines = source_code.split("\n")
        self.functions: List[Dict] = []

import ast
from typing import Any, Dict, List, Optional

_ZERO_INDEX_OFFSET = 1


def _extract_decorators(node: ast.FunctionDef) -> List[str]:
    """Return a list of decorator representations for a function node."""
    decorators: List[str] = []
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name):
            decorators.append(decorator.id)
        elif isinstance(decorator, ast.Attribute):
            decorators.append(ast.dump(decorator))
    return decorators


def _extract_params(node: ast.FunctionDef) -> List[str]:
    """Return a list of parameter names for a function node."""
    return [arg.arg for arg in node.args.args]


def _is_method(params: List[str]) -> bool:
    """Return True if the first parameter indicates a method."""
    return bool(params) and params[0] in ("self", "cls")


def _source_slice(source_lines: List[str], start: int, end: int) -> str:
    """Join source lines from start to end (exclusive) into a single string."""
    return "\n".join(source_lines[start:end])


def _extract_function_info(
    self,
    node: ast.FunctionDef,
    parent_class: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract metadata and source code for a function definition.

    Args:
        node: AST node representing the function definition.
        parent_class: Name of the enclosing class, if any.

    Returns:
        Dictionary containing function metadata such as name, source code,
        line numbers, parameters, decorators, and docstring.

    Raises:
        AttributeError: If required attributes are missing from the AST node.
    """
    start_line = node.lineno - _ZERO_INDEX_OFFSET
    end_line = getattr(node, "end_lineno", start_line + 1)

    source_code = _source_slice(self.source_lines, start_line, end_line)

    decorators = _extract_decorators(node)
    params = _extract_params(node)

    is_method = _is_method(params)
    is_nested = parent_class is not None and not is_method

    full_name = f"{parent_class}.{node.name}" if parent_class else node.name

    return {
        "name": node.name,
        "full_name": full_name,
        "file_path": None,
        "source_code": source_code,
        "start_line": start_line + _ZERO_INDEX_OFFSET,
        "end_line": end_line,
        "num_lines": end_line - start_line,
        "params": params,
        "num_params": len(params),
        "decorators": decorators,
        "is_method": is_method,
        "is_nested": is_nested,
        "parent_class": parent_class,
        "docstring": ast.get_docstring(node),
    }

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Skip __init__ and other dunder methods (they're standard)
        if node.name.startswith("__") and node.name.endswith("__") and node.name != "__init__":
            return

        info = self._extract_function_info(node)
        self.functions.append(info)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        info = self._extract_function_info(node)
        self.functions.append(info)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        """Visit class definitions and extract their methods."""
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info = self._extract_function_info(item, parent_class=node.name)
                self.functions.append(info)
        # Don't visit nested classes recursively (for now)


def extract_functions_from_file(file_path: Path) -> List[Dict]:
    """
    Extract all function definitions from a single Python file.

    Returns:
        List of function info dicts with keys:
            name, full_name, file_path, source_code, start_line, end_line,
            num_lines, params, num_params, decorators, is_method, docstring
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            source_code = f.read()
    except Exception as e:
        print(f"  [WARN] Cannot read {file_path}: {e}", file=sys.stderr)
        return []

    # Skip empty or very short files
    if len(source_code.strip()) < 20:
        return []

    # Try to parse AST
    try:
        tree = ast.parse(source_code, filename=str(file_path))
    except SyntaxError as e:
        print(f"  [WARN] Syntax error in {file_path}: {e}", file=sys.stderr)
        return []

    extractor = FunctionExtractor(source_code)
    extractor.visit(tree)

    # Set file path for each function
    for func in extractor.functions:
        func["file_path"] = str(file_path)

    return extractor.functions


def analyze_repository(repo_path: Path) -> List[Dict]:
    """
    Analyze an entire repository and extract all function definitions.

    Args:
        repo_path: Path to the local repository.

    Returns:
        List of all function info dicts across all Python files.
    """
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

    python_files = find_python_files(repo_path)
    print(f"Found {len(python_files)} Python files in {repo_path}")

    all_functions = []
    for py_file in python_files:
        functions = extract_functions_from_file(py_file)
        all_functions.extend(functions)

    print(f"Extracted {len(all_functions)} functions total")

    return all_functions


def scan_functions(repo_path: Path) -> List[Dict]:
    """
    High-level wrapper: scan repo and return functions with their
    relative paths (for nicer display).
    """
    repo_path = Path(repo_path).resolve()
    functions = analyze_repository(repo_path)

    # Add relative file paths
    for func in functions:
        abs_path = Path(func["file_path"])
        try:
            func["rel_path"] = str(abs_path.relative_to(repo_path))
        except ValueError:
            func["rel_path"] = func["file_path"]

    return functions


import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PYTHON_SUFFIX = ".py"
WARN_FILE_NOT_EXIST = "  [WARN] File does not exist: {}"
WARN_NOT_PYTHON_FILE = "  [WARN] Not a Python file: {}"


def _resolve_path(p: Path | str) -> Path:
    """Resolve a path to its absolute form."""
    return Path(p).resolve()


def _is_valid_python_file(py_path: Path) -> bool:
    """Return True if the path exists and has a .py suffix."""
    if not py_path.exists():
        print(WARN_FILE_NOT_EXIST.format(py_path), file=sys.stderr)
        return False
    if py_path.suffix != PYTHON_SUFFIX:
        print(WARN_NOT_PYTHON_FILE.format(py_path), file=sys.stderr)
        return False
    return True


def _add_relative_path(
    func_info: Dict[str, Any], root: Optional[Path]
) -> None:
    """Add a 'rel_path' key to func_info based on the provided root."""
    absolute_path = Path(func_info["file_path"])
    if root:
        try:
            func_info["rel_path"] = str(absolute_path.relative_to(root))
            return
        except ValueError:
            pass
    func_info["rel_path"] = func_info["file_path"]


def scan_files(
    file_paths: Sequence[Path | str],
    root: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Scan a list of Python files and extract function information.

    Args:
        file_paths: Iterable of paths to Python files to scan.
        root: Optional root directory used to compute relative paths.

    Returns:
        A list of dictionaries, each containing information about a discovered
        function. Each dictionary includes a ``rel_path`` key representing the
        path relative to ``root`` when provided, otherwise the absolute path.

    Raises:
        None.
    """
    root_path = _resolve_path(root) if root else None
    all_functions: List[Dict[str, Any]] = []

    for raw_path in file_paths:
        py_file = _resolve_path(raw_path)
        if not _is_valid_python_file(py_file):
            continue

        functions = extract_functions_from_file(py_file)

        for func in functions:
            _add_relative_path(func, root_path)

        all_functions.extend(functions)

    return all_functions
