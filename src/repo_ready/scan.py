"""Deterministic static scan of test files.

Only recognized test files are scanned. Findings are static evidence: a
``test.network_reference`` finding means a reference appears in source, not
that network activity was observed. Python tests are analysed with ``ast``;
JavaScript/TypeScript tests use comment-stripped lexical matching. The ``.env``
file is never read: documented variable names come only from ``README*`` and
``.env.example`` at the repository root, and variable values are never reported.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

from .models import WARN, Finding

NETWORK_ID = "test.network_reference"
ENV_UNDOCUMENTED_ID = "test.env_undocumented"
ENV_DYNAMIC_ID = "test.env_dynamic"

NETWORK_MESSAGE = (
    "likely static evidence of a network/external-service reference in a test file "
    "(not observed network activity; localhost and container-service URLs included)"
)

EXCLUDED_DIRS = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
)
JS_SUFFIXES = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"})

PY_NETWORK_MODULES = (
    "requests",
    "httpx",
    "aiohttp",
    "socket",
    "urllib.request",
    "http.client",
)

URL_RE = re.compile(r"https?://", re.IGNORECASE)

JS_MODULE_RE = re.compile(
    r"""(?:\bfrom\s*|\brequire\s*\(\s*|\bimport\s*\(\s*|\bimport\s+)"""
    r"""(['"])(?:node:)?(?:fetch|axios|got|node-fetch|http|https|net|dgram|tls)\1"""
)
JS_CALL_RE = re.compile(
    r"(?<![\w$])(?:fetch|axios|got)\s*\("
    r"|(?<![\w$])axios\s*\."
    r"|(?<![\w$])(?:XMLHttpRequest|WebSocket)\b"
    r"|(?<![\w$.])(?:http|https|net|dgram|tls)\s*\.\s*"
    r"(?:request|get|connect|createConnection|createServer|createSocket)\s*\("
)
JS_ENV_DOT_RE = re.compile(r"(?<![\w$])(?:process\.env|import\.meta\.env)\.([A-Za-z_$][\w$]*)")
JS_ENV_BRACKET_RE = re.compile(
    r"""(?<![\w$])(?:process\.env|import\.meta\.env)\s*\[\s*(['"`])([^'"`\n]*)\1\s*\]"""
)
JS_ENV_DYNAMIC_RE = re.compile(r"(?<![\w$])(?:process\.env|import\.meta\.env)\s*\[\s*(?!['\"`\s])")

ENV_ASSIGN_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

Sites = tuple[list[int], list[tuple[str, int]], list[int]]


def scan_repository(root: str | os.PathLike[str]) -> tuple[Finding, ...]:
    """Scan recognized test files under ``root`` and return sorted findings."""
    base = Path(root).resolve()
    documented = _documented_env_names(base)
    network: set[str] = set()
    env_sites: dict[str, set[str]] = {}
    dynamic: set[str] = set()

    for rel, path in _iter_test_files(base):
        if rel.endswith(".py"):
            net, env, dyn = _scan_python(_read_text(path))
        else:
            net, env, dyn = _scan_js(_read_text(path))
        network.update(f"{rel}:{line}" for line in net)
        for name, line in env:
            env_sites.setdefault(name, set()).add(f"{rel}:{line}")
        dynamic.update(f"{rel}:{line}" for line in dyn)

    findings: list[Finding] = []
    if network:
        findings.append(Finding(NETWORK_ID, WARN, NETWORK_MESSAGE, tuple(network)))
    for name in sorted(env_sites):
        if name not in documented:
            findings.append(
                Finding(
                    ENV_UNDOCUMENTED_ID,
                    WARN,
                    f"environment variable {name} is read by a test but not documented "
                    "in README* or .env.example",
                    tuple(env_sites[name]),
                )
            )
    if dynamic:
        findings.append(
            Finding(
                ENV_DYNAMIC_ID,
                WARN,
                "dynamic environment variable access cannot be resolved statically; "
                "variable names are not inferred",
                tuple(dynamic),
            )
        )
    return tuple(findings)


def _read_text(path: Path) -> str:
    """Return the file text, or an empty string when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _test_kind(rel: str) -> bool:
    """Return True when ``rel`` (repo-relative POSIX path) is a recognized test file."""
    parts = rel.split("/")
    name = parts[-1]
    if name.endswith(".py"):
        return name.startswith("test_") or name.endswith("_test.py")
    if Path(name).suffix in JS_SUFFIXES:
        return ".test." in name or ".spec." in name or "__tests__" in parts[:-1]
    return False


def _is_inside_regular_file(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    return path.is_file() and resolved.is_relative_to(root)


def _iter_test_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_DIRS and not d.startswith(".")
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            path = base / name
            rel = path.relative_to(root).as_posix()
            if not _test_kind(rel):
                continue
            if not _is_inside_regular_file(path, root):
                continue
            yield rel, path


def _is_documentation_source(path: Path, root: Path) -> bool:
    """Return True for an in-repo regular file that is not (a link to) ``.env``."""
    return _is_inside_regular_file(path, root) and path.resolve().name != ".env"


def _documented_env_names(root: Path) -> frozenset[str]:
    names: set[str] = set()
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("README") and _is_documentation_source(entry, root):
            names.update(IDENT_RE.findall(_read_text(entry)))
    example = root / ".env.example"
    if _is_documentation_source(example, root):
        for line in _read_text(example).splitlines():
            match = ENV_ASSIGN_RE.match(line)
            if match:
                names.add(match.group(1))
    return frozenset(names)


def _is_py_network(name: str) -> bool:
    return any(name == mod or name.startswith(mod + ".") for mod in PY_NETWORK_MODULES)


def _dotted(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _scan_python(text: str) -> Sites:
    network: list[int] = []
    env: list[tuple[str, int]] = []
    dynamic: list[int] = []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return network, env, dynamic

    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_py_network(alias.name) for alias in node.names):
                network.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod and not node.level:
                if _is_py_network(mod) or any(
                    _is_py_network(f"{mod}.{alias.name}") for alias in node.names
                ):
                    network.append(node.lineno)
        elif isinstance(node, ast.Call):
            dotted = _dotted(node.func)
            if dotted and _is_py_network(dotted):
                network.append(node.lineno)
            is_getenv = dotted == "os.getenv"
            is_get = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and _dotted(node.func.value) == "os.environ"
            )
            if (is_getenv or is_get) and node.args:
                key = node.args[0]
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    env.append((key.value, node.lineno))
                else:
                    dynamic.append(node.lineno)
        elif isinstance(node, ast.Subscript):
            if _dotted(node.value) == "os.environ" and isinstance(node.ctx, ast.Load):
                key = node.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    env.append((key.value, node.lineno))
                else:
                    dynamic.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings and URL_RE.search(node.value):
                network.append(node.lineno)

    return network, env, dynamic


def _strip_js_comments(text: str) -> str:
    """Blank out // and /* */ comments while keeping strings and newlines."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "'\"`":
            j = i + 1
            while j < n and text[j] != ch:
                if text[j] == "\\":
                    j += 1
                elif text[j] == "\n" and ch != "`":
                    break
                j += 1
            end = min(j + 1, n)
            out.append(text[i:end])
            i = end
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _scan_js(text: str) -> Sites:
    network: list[int] = []
    env: list[tuple[str, int]] = []
    dynamic: list[int] = []
    stripped = _strip_js_comments(text)
    for lineno, line in enumerate(stripped.split("\n"), 1):
        if (
            JS_MODULE_RE.search(line)
            or JS_CALL_RE.search(line)
            or URL_RE.search(line)
        ):
            network.append(lineno)
        for match in JS_ENV_DOT_RE.finditer(line):
            env.append((match.group(1), lineno))
        for match in JS_ENV_BRACKET_RE.finditer(line):
            if match.group(1) == "`" and "${" in match.group(2):
                dynamic.append(lineno)
            else:
                env.append((match.group(2), lineno))
        if JS_ENV_DYNAMIC_RE.search(line):
            dynamic.append(lineno)
    return network, env, dynamic
