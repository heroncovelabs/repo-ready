"""List the environment variable keys a Python codebase reads, using :mod:`ast`.

The scan is static: sources are parsed, never imported or executed, and
``os.environ`` is never consulted, so no variable *value* is ever read,
stored or printed.  Default values passed in the code (``os.getenv("PORT",
"8080")``) are not recorded either; a read only notes *whether* it has one.

:func:`scan_env_var_surface` takes a mapping of ``path -> source`` (``str``
or ``bytes``) and returns an :class:`EnvVarSurface`.  :func:`collect_python_sources`
builds that mapping from a directory tree, and :func:`render_env_var_surface`
renders the surface as a Markdown report for a public repo or a private repo.

Detected reads
--------------
- ``os.environ["KEY"]`` (loads only; assignments and ``del`` are writes);
- ``os.getenv("KEY")`` and ``os.getenv("KEY", default)``;
- ``os.environ.get``, ``os.environ.setdefault`` and ``os.environ.pop``;
- ``"KEY" in os.environ`` and ``"KEY" not in os.environ``.

Names are resolved through the file's import bindings, so ``import os as o``,
``from os import environ as env`` and ``from os import getenv`` all match,
while an unrelated local ``environ`` or ``getenv`` does not.  Resolution is
flow-insensitive: every import in a file applies everywhere in that file.

A read whose key is not a string literal (``os.getenv(name)``) is reported
with ``key=None`` so dynamic access stays visible.  Sources that fail to parse
are listed in :attr:`EnvVarSurface.parse_failures` instead of aborting the
scan.  Lines and columns are 1-based, and every result is sorted by path,
position and key, so output never depends on input order.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ACCESSORS",
    "EnvVarRead",
    "EnvVarSurface",
    "ParseFailure",
    "collect_python_sources",
    "render_env_var_surface",
    "scan_env_var_surface",
]

#: Accessor labels, one per detected read form.
ACCESSORS: tuple[str, ...] = ("subscript", "getenv", "get", "setdefault", "pop", "contains")

# fully qualified callee -> accessor label
_CALL_ACCESSORS: dict[str, str] = {
    "os.getenv": "getenv",
    "os.environ.get": "get",
    "os.environ.setdefault": "setdefault",
    "os.environ.pop": "pop",
}
_ENVIRON = "os.environ"

_VISIBILITY_LABELS: dict[str, str] = {"public": "public repo", "private": "private repo"}


@dataclass(frozen=True, order=True)
class EnvVarRead:
    """One static read of an environment variable.

    ``key`` is ``None`` when the key is not a string literal.
    """

    path: str
    line: int
    column: int
    key: str | None
    accessor: str
    has_default: bool


@dataclass(frozen=True, order=True)
class ParseFailure:
    """A source that could not be parsed; ``line`` is ``0`` when unknown."""

    path: str
    line: int
    message: str


@dataclass(frozen=True)
class EnvVarSurface:
    """The result of :func:`scan_env_var_surface`."""

    reads: tuple[EnvVarRead, ...]
    parse_failures: tuple[ParseFailure, ...]

    @property
    def keys(self) -> tuple[str, ...]:
        """Sorted, unique literal keys read anywhere in the scanned sources."""
        return tuple(sorted({read.key for read in self.reads if read.key is not None}))

    @property
    def dynamic_reads(self) -> tuple[EnvVarRead, ...]:
        """Reads whose key could not be determined statically."""
        return tuple(read for read in self.reads if read.key is None)

    def reads_of(self, key: str) -> tuple[EnvVarRead, ...]:
        """All reads of the literal ``key``, in scan order."""
        return tuple(read for read in self.reads if read.key == key)


def _bindings(tree: ast.AST) -> dict[str, str]:
    """Map local names to the ``os`` objects they refer to."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is not None:
                    if alias.name == "os":
                        bindings[alias.asname] = "os"
                elif alias.name.split(".")[0] == "os":
                    bindings["os"] = "os"
        elif isinstance(node, ast.ImportFrom) and node.module == "os" and node.level == 0:
            for alias in node.names:
                if alias.name in ("environ", "getenv"):
                    bindings[alias.asname or alias.name] = f"os.{alias.name}"
    return bindings


def _qualified_name(node: ast.expr, bindings: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _qualified_name(node.value, bindings)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _literal_key(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_read(node: ast.Call, accessor: str, path: str) -> EnvVarRead | None:
    if not node.args and not node.keywords:
        return None  # no key at all: the call fails at runtime and reads nothing
    keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
    if node.args and not isinstance(node.args[0], ast.Starred):
        key_node: ast.expr | None = node.args[0]
    else:
        key_node = keywords.get("key")
    return EnvVarRead(
        path,
        node.lineno,
        node.col_offset + 1,
        None if key_node is None else _literal_key(key_node),
        accessor,
        len(node.args) >= 2 or "default" in keywords,
    )


def _scan_tree(tree: ast.AST, path: str) -> list[EnvVarRead]:
    bindings = _bindings(tree)
    if not bindings:
        return []
    reads: list[EnvVarRead] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if _qualified_name(node.value, bindings) == _ENVIRON:
                key = _literal_key(node.slice)
                reads.append(
                    EnvVarRead(path, node.lineno, node.col_offset + 1, key, "subscript", False)
                )
        elif isinstance(node, ast.Call):
            accessor = _CALL_ACCESSORS.get(_qualified_name(node.func, bindings) or "")
            if accessor is not None:
                read = _call_read(node, accessor, path)
                if read is not None:
                    reads.append(read)
        elif isinstance(node, ast.Compare):
            left = node.left
            for operator, right in zip(node.ops, node.comparators):
                if isinstance(operator, (ast.In, ast.NotIn)) and (
                    _qualified_name(right, bindings) == _ENVIRON
                ):
                    reads.append(
                        EnvVarRead(
                            path,
                            left.lineno,
                            left.col_offset + 1,
                            _literal_key(left),
                            "contains",
                            False,
                        )
                    )
                left = right
    return reads


def _normalize_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"source paths must be strings, got {type(path).__name__}")
    normalized = path.replace("\\", "/")
    if not normalized.strip():
        raise ValueError("source paths must not be empty")
    return normalized


def scan_env_var_surface(sources: Mapping[str, str | bytes]) -> EnvVarSurface:
    """Statically list every environment variable read in ``sources``.

    Args:
        sources: A mapping of file path to Python source text (``str`` or
            ``bytes``).  Backslashes in paths are normalized to ``/``.

    Returns:
        An :class:`EnvVarSurface` with reads sorted by path, line, column and
        key, and parse failures sorted by path.

    Raises:
        TypeError: When ``sources`` is not a mapping, or a path or source has
            the wrong type.
        ValueError: When a path is empty or two paths collide once normalized.
    """
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a mapping of path to source, got {type(sources).__name__}")
    reads: list[EnvVarRead] = []
    failures: list[ParseFailure] = []
    seen: set[str] = set()
    for raw_path, source in sources.items():
        path = _normalize_path(raw_path)
        if path in seen:
            raise ValueError(f"source path {path!r} appears more than once")
        seen.add(path)
        if not isinstance(source, (str, bytes)):
            raise TypeError(f"source for {path!r} must be str or bytes, got {type(source).__name__}")
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError) as error:
            line = getattr(error, "lineno", None) or 0
            message = getattr(error, "msg", None) or str(error)
            failures.append(ParseFailure(path, line, message))
            continue
        reads.extend(_scan_tree(tree, path))
    reads.sort(key=lambda read: (read.path, read.line, read.column, read.key or "", read.accessor))
    return EnvVarSurface(tuple(reads), tuple(sorted(failures)))


def collect_python_sources(root: str | Path) -> dict[str, bytes]:
    """Read every ``*.py`` file under ``root`` as ``relative/posix/path -> bytes``.

    Hidden directories (starting with ``.``) and ``__pycache__`` are skipped.

    Raises:
        TypeError: When ``root`` is not a string or path.
        ValueError: When ``root`` is not an existing directory.
    """
    if not isinstance(root, (str, Path)):
        raise TypeError(f"root must be a str or Path, got {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise ValueError(f"root {str(root)!r} is not a directory")
    sources: dict[str, bytes] = {}
    for file in sorted(base.rglob("*.py")):
        relative = file.relative_to(base)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts[:-1]):
            continue
        if file.is_file():
            sources[relative.as_posix()] = file.read_bytes()
    return sources


def render_env_var_surface(surface: EnvVarSurface, visibility: str = "public") -> str:
    """Render ``surface`` as Markdown for a public repo or a private repo.

    Only keys, locations and accessors appear; values never do.

    Raises:
        TypeError: When ``surface`` is not an :class:`EnvVarSurface`.
        ValueError: When ``visibility`` is not ``"public"`` or ``"private"``.
    """
    if not isinstance(surface, EnvVarSurface):
        raise TypeError(f"surface must be an EnvVarSurface, got {type(surface).__name__}")
    label = _VISIBILITY_LABELS.get(visibility) if isinstance(visibility, str) else None
    if label is None:
        raise ValueError(f"visibility must be 'public' or 'private', got {visibility!r}")

    lines = [
        f"# Environment variable surface ({label})",
        "",
        f"- Keys: {len(surface.keys)}",
        f"- Reads: {len(surface.reads)}",
        f"- Dynamic reads: {len(surface.dynamic_reads)}",
        f"- Unparsed files: {len(surface.parse_failures)}",
        "",
    ]
    if surface.keys:
        lines += ["| Key | Reads | With default | Locations |", "| --- | --- | --- | --- |"]
        for key in surface.keys:
            reads = surface.reads_of(key)
            defaults = sum(read.has_default for read in reads)
            locations = ", ".join(f"`{read.path}:{read.line}`" for read in reads)
            lines.append(f"| `{key}` | {len(reads)} | {defaults} | {locations} |")
        lines.append("")
    else:
        lines += ["No literal environment variable keys were found.", ""]
    if surface.dynamic_reads:
        lines.append("## Dynamic reads")
        lines.append("")
        lines += [
            f"- `{read.path}:{read.line}` ({read.accessor})" for read in surface.dynamic_reads
        ]
        lines.append("")
    if surface.parse_failures:
        lines.append("## Unparsed files")
        lines.append("")
        lines += [
            f"- `{failure.path}:{failure.line}`: {failure.message}"
            for failure in surface.parse_failures
        ]
        lines.append("")
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"
