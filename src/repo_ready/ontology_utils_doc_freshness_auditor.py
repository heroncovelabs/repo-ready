"""Find stale file and symbol references in markdown documentation.

:func:`audit_doc_freshness` compares what a public repo or private repo
documents with what it actually contains.  The function is pure: the caller
supplies both the markdown ``documents`` and the live file-symbol ``manifest``,
so nothing is read from disk, imported or executed.

Inputs
------
``documents`` maps repository-relative markdown paths to their text.
``manifest`` maps the repository-relative path of every existing file to an
iterable of the symbols it defines (empty for files without symbols).  Symbols
are dotted qualified names such as ``load`` or ``Config.load``.

References
----------
Text in fenced code blocks is ignored.  Elsewhere these are checked:

- relative link and image targets (inline or reference definitions), resolved
  from the directory of the document;
- code spans naming a path (``src/app.py``, ``docs/``, ``app.py:12``),
  resolved from the repository root or the document directory.  A bare file
  name matches a file of that name anywhere in the repository;
- ``path::symbol`` code spans, checked against the symbols of that file;
- call-style code spans such as ``load()`` or ``Config.load()``, checked
  against all symbols.  A symbol may be qualified by its enclosing classes or
  module path.  Builtins and standard library calls are skipped;
- with ``include_bare_identifiers=True``, also code spans holding a single
  snake_case or CamelCase identifier.

URLs, anchors, root-absolute paths, globs and placeholders are not checked.
"""

from __future__ import annotations

import builtins
import posixpath
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import unquote

__all__ = [
    "KINDS",
    "MISSING_PATH",
    "MISSING_SYMBOL",
    "DocFinding",
    "DocFreshnessReport",
    "audit_doc_freshness",
    "render_markdown",
]

MISSING_PATH = "missing_path"
MISSING_SYMBOL = "missing_symbol"
KINDS: tuple[str, ...] = (MISSING_PATH, MISSING_SYMBOL)

_FILE_EXTENSIONS = frozenset(
    "c cfg cpp css go h html ini java js json jsx lock md py pyi rs rst sh sql "
    "svg toml ts tsx txt xml yaml yml".split()
)

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_LINK_RE = re.compile(r"\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[^)]*)?\)")
_DEFINITION_RE = re.compile(r"^ {0,3}\[[^\]^]+\]:\s*(<[^>]*>|\S+)")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_PATH_RE = re.compile(r"^[\w.@+-]+(?:/[\w.@+-]+)*/?$")
_LINE_SUFFIX_RE = re.compile(r"(?::\d+(?:[-:]\d+)?|#L\d+(?:-L?\d+)?)$")
_DOTTED = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_CALL_RE = re.compile(rf"^({_DOTTED})\(.*\)$")
_SCOPED_RE = re.compile(r"^([^\s:]+)::([\w.:]+)(?:\[.*\]|\(.*\))?$")
_BARE_RE = re.compile(
    r"^(?:[A-Za-z_]\w*\.)*"
    r"(?:_*[a-z][a-z0-9]*(?:_[a-z0-9]+)+|(?:[A-Z][a-z0-9]+){2,})$"
)


@dataclass(frozen=True, order=True)
class DocFinding:
    """A stale reference found at ``line`` of ``document``."""

    document: str
    line: int
    kind: str
    reference: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocFreshnessReport:
    """Sorted findings plus the number of documents and references checked."""

    findings: tuple[DocFinding, ...]
    documents_checked: int
    references_checked: int

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "documents_checked": self.documents_checked,
            "references_checked": self.references_checked,
            "findings": [finding.to_dict() for finding in self.findings],
        }


class _Index:
    """Lookup tables derived from the manifest."""

    def __init__(self, files: dict[str, frozenset[str]]) -> None:
        self.files = files
        self.names = {posixpath.basename(path) for path in files}
        self.directories: set[str] = set()
        self.symbols: set[str] = set()
        for path, symbols in files.items():
            parts = path.split("/")
            self.directories.update("/".join(parts[:end]) for end in range(1, len(parts)))
            module = posixpath.splitext(path)[0].split("/")
            if module[-1] == "__init__":
                module.pop()
            for symbol in symbols:
                self.symbols.update(_suffixes(module, symbol))

    def has(self, path: str, directory_only: bool) -> bool:
        return path in self.directories or (not directory_only and path in self.files)


def _suffixes(module: list[str], symbol: str) -> set[str]:
    """Return every dotted spelling of ``symbol`` defined in ``module``."""
    qualname = symbol.split(".")
    parts = module + qualname
    # A spelling must include at least the symbol's own (last) name.
    return {".".join(parts[start:]) for start in range(len(parts))}


def _normalize_path(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} path must be a string, got {type(value).__name__}")
    path = posixpath.normpath(value.replace("\\", "/"))
    if (
        not value.strip()
        or path in (".", "..")
        or path.startswith(("/", "../"))
        or re.match(r"^[A-Za-z]:", path)
    ):
        raise ValueError(f"{context} path must be repository-relative, got {value!r}")
    return path


def _manifest(manifest: object) -> dict[str, frozenset[str]]:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"manifest must be a mapping, got {type(manifest).__name__}")
    files: dict[str, frozenset[str]] = {}
    for raw_path, symbols in manifest.items():
        path = _normalize_path(raw_path, "manifest")
        if path in files:
            raise ValueError(f"manifest lists {path!r} more than once")
        if isinstance(symbols, (str, bytes)) or not isinstance(symbols, Iterable):
            raise TypeError(f"symbols of {path!r} must be an iterable of strings")
        names: set[str] = set()
        for symbol in symbols:
            if not isinstance(symbol, str):
                raise TypeError(f"symbols of {path!r} must be strings")
            name = symbol.strip().replace("::", ".")
            if not name:
                raise ValueError(f"symbols of {path!r} must not be empty")
            names.add(name)
        files[path] = frozenset(names)
    return files


def _documents(documents: object) -> dict[str, str]:
    if not isinstance(documents, Mapping):
        raise TypeError(f"documents must be a mapping, got {type(documents).__name__}")
    texts: dict[str, str] = {}
    for raw_path, text in documents.items():
        path = _normalize_path(raw_path, "document")
        if path in texts:
            raise ValueError(f"documents lists {path!r} more than once")
        if not isinstance(text, str):
            raise TypeError(f"text of {path!r} must be a string")
        texts[path] = text
    return texts


def _references(text: str) -> Iterable[tuple[int, str, str]]:
    """Yield ``(line_number, source, token)`` for spans and links in prose."""
    fence = ""
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
            continue
        if match and not (match[1][0] == "`" and "`" in match[2]):
            fence = match[1]
            continue
        for span in _CODE_SPAN_RE.finditer(line):
            yield number, "code", span[2].strip()
        prose = _CODE_SPAN_RE.sub("code", line)
        for link in _LINK_RE.finditer(prose):
            yield number, "link", link[1]
        definition = _DEFINITION_RE.match(prose)
        if definition:
            yield number, "link", definition[1]


def _from_document(document: str, path: str) -> str:
    return posixpath.normpath(posixpath.join(posixpath.dirname(document), path))


def _check_link(document: str, token: str, index: _Index) -> tuple[str, str] | None | bool:
    """Return ``False`` if not checkable, ``None`` if fresh, else a problem."""
    target = token.strip("<>").strip()
    path = unquote(re.split(r"[#?]", target, maxsplit=1)[0])
    if not path or path.startswith("/") or _SCHEME_RE.match(target):
        return False
    resolved = _from_document(document, path)
    if resolved == "." or index.has(resolved, path.endswith("/")):
        return None
    return MISSING_PATH, f"link target {target!r} does not exist"


def _find_path(document: str, path: str, index: _Index) -> list[str] | None:
    """Return the files or directory matching ``path``; ``None`` if not a path."""
    if not _PATH_RE.match(path) or path.strip("./") == "":
        return None
    directory_only = path.endswith("/")
    candidates = [posixpath.normpath(path), _from_document(document, path)]
    found = [c for c in candidates if index.has(c, directory_only)]
    if found:
        return found[:1]
    name = posixpath.basename(path.rstrip("/"))
    stem, dot, extension = name.rpartition(".")
    is_file = bool(stem and dot) and extension.lower() in _FILE_EXTENSIONS
    if "/" not in path:
        if name in index.names:
            return sorted(f for f in index.files if posixpath.basename(f) == name)
        return [] if is_file else None
    # Slashed prose such as ``read/write`` is not treated as a path.
    first = path.split("/", 1)[0]
    if directory_only or is_file or first in index.directories or first in (".", ".."):
        return []
    return None


def _is_external(name: str) -> bool:
    head = name.split(".", 1)[0]
    return head in sys.stdlib_module_names or hasattr(builtins, head)


def _check_code(
    document: str, token: str, index: _Index, bare: bool
) -> tuple[str, str] | None | bool:
    """Return ``False`` if not checkable, ``None`` if fresh, else a problem."""
    scoped = _SCOPED_RE.match(token)
    if scoped:
        path, symbol = scoped[1], scoped[2].replace("::", ".")
        files = _find_path(document, path, index)
        if files is None:
            return False
        if not files:
            return MISSING_PATH, f"file {path!r} does not exist"
        if any(symbol in index.files.get(f, ()) for f in files):
            return None
        return MISSING_SYMBOL, f"symbol {symbol!r} is not defined in {path!r}"

    path = _LINE_SUFFIX_RE.sub("", token)
    files = _find_path(document, path, index)
    if files:
        return None

    call = _CALL_RE.match(token)
    if call:
        name = call[1]
    elif files is not None:
        return MISSING_PATH, f"path {path!r} does not exist"
    elif bare and _BARE_RE.match(token):
        name = token
    else:
        return False
    if name in index.symbols:
        return None
    if _is_external(name):
        return False
    return MISSING_SYMBOL, f"symbol {name!r} is not defined in any file"


def audit_doc_freshness(
    documents: object,
    manifest: object,
    *,
    ignore: Iterable[str] = (),
    include_bare_identifiers: bool = False,
) -> DocFreshnessReport:
    """Compare references in ``documents`` with the live ``manifest``.

    ``ignore`` holds exact code span texts or link targets to skip.  The result
    does not depend on the order of the inputs.

    Raises:
        TypeError: When an argument, document, path or symbol has the wrong type.
        ValueError: When a path is not repository-relative or is listed twice,
            or a symbol is empty.
    """
    if isinstance(ignore, (str, bytes)):
        raise TypeError("ignore must be an iterable of strings, not a single string")
    ignored = frozenset(ignore)
    index = _Index(_manifest(manifest))
    texts = _documents(documents)

    findings: set[DocFinding] = set()
    checked: set[tuple[str, int, str, str]] = set()
    for document, text in texts.items():
        for line, source, token in _references(text):
            if token in ignored:
                continue
            if source == "link":
                result = _check_link(document, token, index)
            else:
                result = _check_code(document, token, index, include_bare_identifiers)
            if result is False:
                continue
            checked.add((document, line, source, token))
            if result:
                kind, message = result
                findings.add(DocFinding(document, line, kind, token, message))

    return DocFreshnessReport(tuple(sorted(findings)), len(texts), len(checked))


def render_markdown(report: DocFreshnessReport) -> str:
    """Render ``report`` as a deterministic markdown summary."""
    lines = [
        "# Graded documentation freshness",
        "",
        f"Status: {'PASS' if report.ok else 'FAIL'}",
        f"Documents checked: {report.documents_checked}",
        f"References checked: {report.references_checked}",
    ]
    if report.findings:
        lines.append("")
        lines.extend(
            f"- {finding.document}:{finding.line} [{finding.kind}] {finding.message}"
            for finding in report.findings
        )
    lines.extend(["", "The Ormas team"])
    return "\n".join(lines) + "\n"
