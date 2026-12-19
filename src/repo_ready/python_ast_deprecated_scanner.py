"""Detect deprecated Python standard-library imports and calls with :mod:`ast`.

``scan_python_deprecations`` takes a mapping of ``path -> source text`` and
returns one :class:`AstDeprecationHit` per offending construct, each carrying
the exact source span and the modern replacement.

Rules
-----
- Module imports: ``distutils``, ``imp``, ``cgi``, ``cgitb``, ``asyncore``,
  ``asynchat`` and ``pkg_resources`` (including any submodule, such as
  ``distutils.core``).  ``import`` statements are reported at the span of
  the offending alias; ``from ... import`` statements at the whole statement.
  Relative imports are never matched.
- Calls: ``datetime.datetime.utcnow()`` and ``unittest.makeSuite()``.  The
  callee is resolved through the file's import bindings, so
  ``from datetime import datetime as dt; dt.utcnow()`` matches while a call
  on an unimported local name does not.  Resolution is flow-insensitive: all
  imports in a file apply everywhere and re-assignments are not tracked.

Spans use 1-based lines and 1-based columns; ``end_column`` is exclusive.
Sources that fail to parse yield a single ``parse-error`` hit at the
reported error location instead of aborting the scan.  Output is sorted by
path, then position, then rule id, so results are deterministic.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["AstDeprecationHit", "scan_python_deprecations"]

PARSE_ERROR = "parse-error"

# module -> (rule id, replacement)
_DEPRECATED_MODULES: dict[str, tuple[str, str]] = {
    "distutils": (
        "distutils-import",
        "setuptools, packaging, sysconfig or shutil",
    ),
    "imp": ("imp-import", "importlib"),
    "cgi": (
        "cgi-import",
        "email.message, urllib.parse or the multipart package",
    ),
    "cgitb": ("cgitb-import", "traceback or faulthandler"),
    "asyncore": ("asyncore-import", "asyncio"),
    "asynchat": ("asynchat-import", "asyncio"),
    "pkg_resources": (
        "pkg_resources-import",
        "importlib.metadata or importlib.resources",
    ),
}

# fully qualified callee -> (rule id, replacement)
_DEPRECATED_CALLS: dict[str, tuple[str, str]] = {
    "datetime.datetime.utcnow": (
        "datetime-utcnow",
        "datetime.datetime.now(datetime.UTC)",
    ),
    "unittest.makeSuite": (
        "unittest-makesuite",
        "unittest.TestLoader().loadTestsFromTestCase",
    ),
}


@dataclass(frozen=True)
class AstDeprecationHit:
    """One deprecated construct at an exact source span."""

    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    rule_id: str
    symbol: str
    message: str
    replacement: str


def scan_python_deprecations(
    source_map: Mapping[str, str],
) -> list[AstDeprecationHit]:
    """Scan every ``path -> source`` entry and return the sorted hits."""
    hits: list[AstDeprecationHit] = []
    for path in sorted(source_map):
        hits.extend(_scan_source(path, source_map[path]))
    hits.sort(key=lambda h: (h.path, h.line, h.column, h.rule_id, h.symbol))
    return hits


def _scan_source(path: str, source: str) -> list[AstDeprecationHit]:
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        line = getattr(exc, "lineno", None) or 1
        column = getattr(exc, "offset", None) or 1
        detail = getattr(exc, "msg", None) or str(exc)
        return [
            AstDeprecationHit(
                path=path,
                line=line,
                column=column,
                end_line=line,
                end_column=column,
                rule_id=PARSE_ERROR,
                symbol="",
                message=f"could not parse source: {detail}",
                replacement="",
            )
        ]

    # Split only on the line endings the tokenizer recognises.
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    bindings = _import_bindings(tree)
    hits: list[AstDeprecationHit] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _deprecated_root(alias.name)
                if root is not None:
                    hits.append(
                        _module_hit(path, lines, alias, alias.name, root)
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = _deprecated_root(node.module)
                if root is not None:
                    hits.append(
                        _module_hit(path, lines, node, node.module, root)
                    )
        elif isinstance(node, ast.Call):
            target = _resolve(node.func, bindings)
            if target in _DEPRECATED_CALLS:
                rule_id, replacement = _DEPRECATED_CALLS[target]
                hits.append(
                    _hit(
                        path,
                        lines,
                        node,
                        rule_id,
                        target,
                        f"{target}() is deprecated",
                        replacement,
                    )
                )
    return hits


def _import_bindings(tree: ast.AST) -> dict[str, str]:
    """Map each locally bound name to the dotted name it was imported as."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bindings[alias.asname] = alias.name
                else:
                    head = alias.name.split(".", 1)[0]
                    bindings[head] = head
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            for alias in node.names:
                if alias.name != "*":
                    local = alias.asname or alias.name
                    bindings[local] = f"{node.module}.{alias.name}"
    return bindings


def _resolve(node: ast.expr, bindings: Mapping[str, str]) -> str | None:
    """Resolve a ``Name``/``Attribute`` chain to an imported dotted name."""
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in bindings:
        return None
    return ".".join([bindings[node.id], *reversed(attrs)])


def _deprecated_root(module: str) -> str | None:
    root = module.split(".", 1)[0]
    return root if root in _DEPRECATED_MODULES else None


def _module_hit(
    path: str,
    lines: list[str],
    node: ast.alias | ast.ImportFrom,
    module: str,
    root: str,
) -> AstDeprecationHit:
    rule_id, replacement = _DEPRECATED_MODULES[root]
    return _hit(
        path,
        lines,
        node,
        rule_id,
        module,
        f"module {root!r} is deprecated or removed",
        replacement,
    )


def _char_column(lines: list[str], line: int, byte_offset: int) -> int:
    """Convert an ast UTF-8 byte offset into a 1-based character column."""
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    prefix = text.encode("utf-8")[:byte_offset]
    return len(prefix.decode("utf-8", errors="ignore")) + 1


def _hit(
    path: str,
    lines: list[str],
    node: ast.alias | ast.stmt | ast.expr,
    rule_id: str,
    symbol: str,
    message: str,
    replacement: str,
) -> AstDeprecationHit:
    end_line = node.end_lineno if node.end_lineno is not None else node.lineno
    end_col = node.end_col_offset
    if end_col is None:
        end_col = node.col_offset
    return AstDeprecationHit(
        path=path,
        line=node.lineno,
        column=_char_column(lines, node.lineno, node.col_offset),
        end_line=end_line,
        end_column=_char_column(lines, end_line, end_col),
        rule_id=rule_id,
        symbol=symbol,
        message=message,
        replacement=replacement,
    )
