"""Static SQLite-construct scanner for a public repo or private repo.

Pure standard library.  The scanner never imports or executes the code it
reads.  It parses Python sources with :mod:`ast` and catalogs SQLite-specific
constructs found inside string literals:

``pragma``
    ``PRAGMA name`` statements.
``indexed_by``
    ``INDEXED BY index_name`` clauses.
``insert_or_ignore`` / ``insert_or_replace``
    ``INSERT OR IGNORE`` and ``INSERT OR REPLACE`` statements.
``rowid``
    The ``rowid`` (also ``_rowid_`` and ``oid``) column alias.
``json_extract``
    ``json_extract(`` calls.

Results are deterministic: findings are sorted by path, line, column and
construct.  A Graded run can compare :func:`summarize` output between runs.
"""

from __future__ import annotations

import ast
import dataclasses
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

CONSTRUCTS: Tuple[str, ...] = (
    "pragma",
    "indexed_by",
    "insert_or_ignore",
    "insert_or_replace",
    "rowid",
    "json_extract",
)

_IDENT = r"[\"`\[]?[A-Za-z_][A-Za-z0-9_.]*[\"`\]]?"

_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("pragma", re.compile(r"\bPRAGMA\s+(" + _IDENT + r")", re.IGNORECASE)),
    ("indexed_by", re.compile(r"\bINDEXED\s+BY\s+(" + _IDENT + r")", re.IGNORECASE)),
    ("insert_or_ignore", re.compile(r"\bINSERT\s+OR\s+(IGNORE)\b", re.IGNORECASE)),
    ("insert_or_replace", re.compile(r"\bINSERT\s+OR\s+(REPLACE)\b", re.IGNORECASE)),
    ("rowid", re.compile(r"(?<![A-Za-z0-9_.])(_?rowid_?|oid)(?![A-Za-z0-9_])", re.IGNORECASE)),
    ("json_extract", re.compile(r"\b(json_extract)\s*\(", re.IGNORECASE)),
)

_SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "node_modules", ".tox", ".mypy_cache", ".pytest_cache"}
)


@dataclasses.dataclass(frozen=True)
class SqliteFinding:
    """One construct occurrence."""

    path: str
    line: int
    column: int
    construct: str
    detail: str

    def as_dict(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ScanError:
    """A file that could not be scanned."""

    path: str
    message: str


@dataclasses.dataclass(frozen=True)
class ScanReport:
    """Findings plus files that failed to parse."""

    findings: Tuple[SqliteFinding, ...]
    errors: Tuple[ScanError, ...]
    files_scanned: int


def _sort_key(f: SqliteFinding) -> Tuple[str, int, int, str, str]:
    return (f.path, f.line, f.column, f.construct, f.detail)


def _scan_text(text: str, path: str, line: int, col: int) -> List[SqliteFinding]:
    out: List[SqliteFinding] = []
    for construct, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            before = text[: m.start()]
            nl = before.count("\n")
            if nl:
                column = m.start() - before.rfind("\n") - 1
            else:
                column = col + m.start()
            if construct in ("pragma", "indexed_by"):
                detail = m.group(1).strip("\"`[]").lower()
            else:
                detail = m.group(1).lower()
            out.append(SqliteFinding(path, line + nl, column, construct, detail))
    return out


def scan_source(source: str, path: str = "<string>") -> List[SqliteFinding]:
    """Scan Python ``source`` text; raise ``ValueError`` on invalid input."""
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"cannot parse {path}: {exc}") from exc
    findings: List[SqliteFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            findings.extend(_scan_text(node.value, path, node.lineno, node.col_offset))
    return sorted(set(findings), key=_sort_key)


def scan_file(file_path: str, display_path: Optional[str] = None) -> List[SqliteFinding]:
    """Scan one Python file."""
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {file_path}: {exc}") from exc
    return scan_source(text, display_path or file_path.replace(os.sep, "/"))


def _iter_python_files(root: str) -> Iterable[str]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def scan_tree(root: str) -> ScanReport:
    """Scan every ``.py`` file under ``root`` (a directory or a single file)."""
    if not isinstance(root, str) or not root:
        raise ValueError("root must be a non-empty string")
    if os.path.isfile(root):
        files = [root]
    elif os.path.isdir(root):
        files = list(_iter_python_files(root))
    else:
        raise ValueError(f"root does not exist: {root}")
    findings: List[SqliteFinding] = []
    errors: List[ScanError] = []
    for file_path in files:
        if os.path.isdir(root):
            rel = os.path.relpath(file_path, root)
        else:
            rel = os.path.basename(file_path)
        rel = rel.replace(os.sep, "/")
        try:
            findings.extend(scan_file(file_path, rel))
        except ValueError as exc:
            errors.append(ScanError(rel, str(exc)))
    return ScanReport(
        tuple(sorted(findings, key=_sort_key)),
        tuple(sorted(errors, key=lambda e: e.path)),
        len(files),
    )


def summarize(findings: Iterable[SqliteFinding]) -> Dict[str, int]:
    """Count findings per construct; every known construct is present."""
    counts = {name: 0 for name in CONSTRUCTS}
    for f in findings:
        if f.construct not in counts:
            raise ValueError(f"unknown construct: {f.construct}")
        counts[f.construct] += 1
    return counts


def render_report(report: ScanReport) -> str:
    """Render a plain-text catalog for a public repo or private repo."""
    lines = [f"SQLite construct scan: {report.files_scanned} files, {len(report.findings)} findings"]
    for name, count in summarize(report.findings).items():
        lines.append(f"  {name}: {count}")
    for f in report.findings:
        lines.append(f"{f.path}:{f.line}:{f.column}: {f.construct} {f.detail}")
    for e in report.errors:
        lines.append(f"error: {e.path}: {e.message}")
    return "\n".join(lines) + "\n"
