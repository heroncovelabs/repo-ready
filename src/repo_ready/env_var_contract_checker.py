"""Compare environment variable reads in source files with a declared contract.

Pure standard library and purely static: source text is parsed with
:mod:`ast` (Python) or scanned with regular expressions (JavaScript, Rust, Go,
shell snippets in JSON) and never imported or executed.
:func:`checkEnvVarContract` returns a deterministic, sorted list of
:class:`EnvVarFinding`:

- ``undeclared_read``: a variable that source files read but the contract does
  not declare, or declares with ``required=False`` (optional);
- ``unused_declaration``: a variable the contract declares as required that no
  source file reads.

The contract
------------
``contract`` is either a mapping of variable names to declaration metadata or an
iterable of declarations.  A declaration is a bare variable name (``"PORT"``)
or a mapping with a ``name`` key and optional metadata.  Only one piece of
metadata is interpreted:

- ``required`` (bool, default ``True``): a variable declared optional
  (``required=False``) is allowed to go unread; when the code does read it, it
  counts as declared.  A variable declared both ways is required.

A bare mapping value behaves like a declaration that only carries ``name``:
``{"PORT": "the listening port"}`` declares ``PORT``.  All other metadata,
including values that could hold secrets, is ignored and never enters the
report.  Names are case-sensitive.  A variable name must be a non-empty string
without whitespace or ``=``.  Malformed declarations raise :class:`TypeError`
(wrong type, non-boolean ``required``) or :class:`ValueError` (empty or
unusable name).  A bare string contract is treated as one variable name.

The files
---------
``files`` is a mapping of repository-relative path to file content: the file
text, a sequence of lines (joined with ``"\\n"``), or ``None``/``"<file>"`` to
read the file at the key's path on disk (missing, non-regular, symlinked and
unreadable files are skipped).  A directory path (``str`` or ``Path``) may be
given instead, in which case scannable files below it are walked, skipping
``.git``, ``.venv``, ``venv``, ``node_modules`` and ``__pycache__`` without
following symlinks.  Keys are used as the reported path, normalised to ``/``
separators without a leading ``./``; an absolute key that lies inside the
current directory is reported relative to it.  A non-string path raises
:class:`TypeError`, as does file content of another type.

Files are scanned by suffix: ``.py``/``.pyw`` with :mod:`ast`, ``.ipynb`` cell
sources with :mod:`ast`, ``.js``/``.jsx``/``.mjs``/``.cjs``/``.ts``/``.tsx``/
``.mts``/``.cts`` with regular expressions, ``.rs`` and ``.go`` with regular
expressions, and ``.json`` with :mod:`json`, scanning every string value in it
for shell-style reads (``$NAME``, ``${NAME}``, ``os.getenv("NAME")``).  Other
files are ignored, and files that cannot be parsed or decoded are skipped
rather than raised.

Reads recognised in Python source
---------------------------------
- ``os.environ["NAME"]``, ``os.environ.get("NAME", ...)``, ``os.getenv(...)``
  and the ``environb`` byte variants, including ``os.environ.pop``,
  ``os.environ.setdefault`` and ``os.environ.__getitem__``;
- ``from os import environ, getenv`` and ``from os import environ as env``,
  ``from os import getenv as load_env`` and ``import os as operating_system``;
- aliases assigned from them: ``get = os.getenv``, ``env = os.environ``,
  ``env = dict(os.environ)``, ``env = os.environ.copy()``;
- a snippet with no ``os`` import at all is still scanned for ``os.getenv(...)``.

Only string-literal names are reads: plain constants (adjacent literal
concatenation included) and f-strings made only of constant parts.  Dynamic
keys such as ``os.environ[name]`` or ``os.getenv(f"PREFIX_{name}")`` are
skipped, as are empty names, ``os.putenv("NAME", value)`` writes and method
calls such as ``os.environ.keys()``.  Attribute access is resolved by name, so
an ``import os`` is not required for a snippet that calls ``os.getenv``.

Reads recognised in other source files
--------------------------------------
- JavaScript/TypeScript: ``process.env.NAME``, ``process.env["NAME"]``,
  ``process.envb.NAME``, ``import.meta.env.NAME`` and
  ``process["env"]["NAME"]``.  Comments and text inside string literals are
  ignored.
- Rust: ``Env::var("NAME")`` and ``Env::var_os("NAME")``.
- Go: ``os.Getenv("NAME")`` and ``os.LookupEnv("NAME")``.

Findings
--------
A finding is frozen and holds ``kind`` (one of :data:`KINDS`), ``variable``,
``path``, ``line``, ``column`` and ``message``.  ``line`` and ``column`` are
1-based and locate the line and expression of the read; an unused declaration
has ``path=""``, ``line=0`` and ``column=0``.  Findings are de-duplicated and
sorted by kind in :data:`KINDS` order, then variable name, path, line and
column, so they never depend on input order.  Every undeclared read is its own
finding.  ``message`` is a deterministic summary that never contains file
content or declared values.
"""

from __future__ import annotations

import ast
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "KINDS",
    "UNDECLARED_READ",
    "UNUSED_DECLARATION",
    "EnvVarFinding",
    "checkEnvVarContract",
    "findEnvVarReads",
]

#: Finding kinds, in report order.
UNDECLARED_READ = "undeclared_read"
UNUSED_DECLARATION = "unused_declaration"
KINDS: tuple[str, ...] = (UNDECLARED_READ, UNUSED_DECLARATION)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Suffixes scanned as JavaScript/TypeScript, Python, Rust, Go and JSON.
_JS_SUFFIXES = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"})
_PYTHON_SUFFIXES = frozenset({".py", ".pyw"})
_OTHER_SUFFIXES = frozenset({".rs", ".go", ".json"})
_SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})
#: Mapping methods that read a key, with the keyword that names it.
_MAPPING_READS = {"get": ("key",), "pop": ("key",), "setdefault": ("key",), "__getitem__": ("key",)}
_NAME_KEYWORDS = ("key", "name")
#: ``os.environ``-like attributes: mapping names and call names.
_ENVIRON_ATTRS = ("environ", "environb")

#: Read patterns for non-Python files.
_JS_DOT_READ = re.compile(r"\b(?:process|import\.meta)\.env(?:b)?\.([A-Za-z_$][A-Za-z0-9_$]*)")
_JS_BRACKET_READ = re.compile(
    r"\b(?:process|import\.meta)\.env(?:b)?\s*\[\s*['\"]([A-Za-z_$][A-Za-z0-9_$]*)['\"]\s*\]"
)
_JS_QUOTED_OBJECT_READ = re.compile(
    r"\b(?:process|import\.meta)\s*\[\s*['\"](env(?:b)?)['\"]\s*\]\s*"
    r"(?:\.\s*([A-Za-z_$][A-Za-z0-9_$]*)|\[\s*['\"]([A-Za-z_$][A-Za-z0-9_$]*)['\"]\s*\])"
)
_RUST_READ = re.compile(r"\bEnv::var(?:_os)?\s*\(\s*\"([A-Za-z_][A-Za-z0-9_]*)\"\s*\)")
_GO_READ = re.compile(r"\bos\.(?:Getenv|LookupEnv)\(\s*\"([A-Za-z_][A-Za-z0-9_]*)\"\s*\)")
_SHELL_READ = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)[^}]*\}"
    r"|\$([A-Za-z_][A-Za-z0-9_]*)"
    r"|\bos\.getenv\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\)"
)


@dataclass(frozen=True)
class EnvVarFinding:
    """One result of :func:`checkEnvVarContract`.

    ``kind`` is :data:`UNDECLARED_READ` (source reads a variable the contract
    does not declare as required) or :data:`UNUSED_DECLARATION` (the contract
    declares a required variable no source reads).  ``path``, ``line`` and
    ``column`` locate a read (1-based); an unused declaration has ``""``, ``0``
    and ``0``.
    """

    kind: str
    variable: str
    path: str
    line: int
    column: int
    message: str

    @property
    def location(self) -> str:
        """``path:line:column`` of a read, or ``""`` for an unused declaration."""
        if not self.path:
            return ""
        return f"{self.path}:{self.line}:{self.column}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_name(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError(f"{context} must not be empty")
    if any(char.isspace() for char in name) or "=" in name:
        raise ValueError(f"{context} must be a plain variable name, got {value!r}")
    return name


def _required_flag(metadata: Mapping[object, object], name: str) -> bool:
    required = metadata.get("required", True)
    if required is None:
        return True
    if isinstance(required, bool):
        return required
    raise TypeError(f"declaration {name!r} has a non-boolean 'required' flag")


def _declarations(contract: object) -> tuple[set[str], set[str]]:
    """Return ``(declared, required)`` variable names.

    ``declared`` holds every variable the contract names; ``required`` holds
    those that must be read.  A variable declared optional (``required=False``)
    is declared but not required, and a variable declared both ways is required.
    """
    declared: set[str] = set()
    required: set[str] = set()
    if isinstance(contract, (str, bytes)):
        raw = contract.decode() if isinstance(contract, bytes) else contract
        name = _normalize_name(raw, "contract")
        return {name}, {name}
    if isinstance(contract, Mapping):
        for raw_name, metadata in contract.items():
            name = _normalize_name(raw_name, "contract variable name")
            declared.add(name)
            if isinstance(metadata, Mapping):
                if "name" in metadata and not isinstance(metadata["name"], str):
                    raise TypeError(f"declaration {name!r} has a non-string 'name'")
                if _required_flag(metadata, name):
                    required.add(name)
            elif isinstance(metadata, bool):
                # A bare ``False`` marks the declaration optional.
                if metadata:
                    required.add(name)
            else:
                required.add(name)
        return declared, required
    if isinstance(contract, Iterable):
        for item in contract:
            if isinstance(item, str):
                name = _normalize_name(item, "contract declaration")
                declared.add(name)
                required.add(name)
            elif isinstance(item, Mapping):
                if "name" not in item:
                    raise ValueError(f"contract declaration mapping has no 'name': {item!r}")
                name = _normalize_name(item["name"], "contract declaration name")
                declared.add(name)
                if _required_flag(item, name):
                    required.add(name)
            else:
                raise TypeError(
                    f"contract declarations must be strings or mappings, got {type(item).__name__}"
                )
        return declared, required
    raise TypeError(
        f"contract must be a mapping or an iterable of declarations, got {type(contract).__name__}"
    )


def _normalize_key(raw: str) -> str:
    """Return a mapping key in report form: POSIX separators, no leading ``./``."""
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _report_path(raw: str) -> str:
    """Return the path reported for a read: relative to cwd for keys below it."""
    path = _normalize_key(raw)
    if os.path.isabs(path):
        try:
            rel = os.path.relpath(os.path.normpath(path), os.getcwd())
        except ValueError:
            return os.path.basename(path)
        return rel.replace("\\", "/")
    return path


def _read_regular_file(path: str) -> str | None:
    """Read ``path`` as UTF-8 text if it is a regular file (not a symlink), else ``None``."""
    if not path:
        return None
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _lines_text(lines: Sequence[object]) -> str:
    parts: list[str] = []
    for line in lines:
        if not isinstance(line, str):
            raise TypeError(f"file lines must be strings, got {type(line).__name__}")
        parts.append(line)
    return "\n".join(parts)


def _file_text(key: str, source: object) -> str | None:
    """Return the text for one file mapping entry."""
    if source is None or (isinstance(source, str) and source == "<file>"):
        return _read_regular_file(key)
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", errors="replace")
    if isinstance(source, Mapping):
        for field in ("text", "content", "source"):
            if field not in source:
                continue
            value = source[field]
            if value is None:
                return _read_regular_file(key)
            if isinstance(value, Mapping):
                break
            return _file_text(key, value)
        raise TypeError("file mapping needs a text-bearing 'text', 'content' or 'source' key")
    if isinstance(source, Sequence):
        return _lines_text(source)
    raise TypeError(f"file content must be text or a sequence of lines, got {type(source).__name__}")


def _scannable(path: str) -> bool:
    suffix = Path(path).suffix.lower()
    return (
        suffix in _PYTHON_SUFFIXES
        or suffix == ".ipynb"
        or suffix in _JS_SUFFIXES
        or suffix in _OTHER_SUFFIXES
    )


def _walk_directory(root: Path) -> list[tuple[str, str]]:
    if root.is_symlink() or not root.is_dir():
        return []
    scanned: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIPPED_DIRS and not Path(dirpath, name).is_symlink()
        )
        for name in sorted(filenames):
            if not _scannable(name):
                continue
            full = Path(dirpath, name)
            text = _read_regular_file(str(full))
            if text is not None:
                scanned.append((full.relative_to(root).as_posix(), text))
    return scanned


def _iter_files(files: object) -> list[tuple[str, str]]:
    """Return ``(reported_path, text)`` pairs for every file to scan."""
    if isinstance(files, (str, os.PathLike)):
        return _walk_directory(Path(files))
    if isinstance(files, Mapping):
        pairs: list[tuple[str, str]] = []
        for raw_key, source in files.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"file paths must be strings, got {type(raw_key).__name__}")
            text = _file_text(raw_key, source)
            if text is not None:
                pairs.append((_report_path(raw_key), text))
        return pairs
    raise TypeError(f"files must be a mapping or a directory path, got {type(files).__name__}")


# ---------------------------------------------------------------------------
# Python reads


def _literal_string(node: ast.expr | None) -> str | None:
    """Return the string literal ``node`` names (constant or constant f-string), else ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value or None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            item = value.value if isinstance(value, ast.FormattedValue) else value
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                parts.append(item.value)
            else:
                return None
        return "".join(parts) or None
    return None


def _literal_bytes(node: ast.expr | None) -> str | None:
    """Return the ASCII text of a bytes literal ``node`` (adjacent literals included), else ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        try:
            return node.value.decode("ascii") or None
        except UnicodeDecodeError:
            return None
    return None


def _argument(call: ast.Call, index: int, keywords: tuple[str, ...]) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    for keyword in keywords:
        for item in call.keywords:
            if item.arg == keyword:
                return item.value
    return None


def _os_aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Return local names bound to ``os``, to ``os.environ``-like objects and to ``os.getenv``."""
    os_names: set[str] = set()
    environ_names: set[str] = set()
    getenv_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_names.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module == "os":
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in _ENVIRON_ATTRS:
                    environ_names.add(local)
                elif alias.name == "getenv":
                    getenv_names.add(local)
    return os_names, environ_names, getenv_names


def _is_environ(node: ast.expr, os_names: set[str], environ_names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in environ_names
    return (
        isinstance(node, ast.Attribute)
        and node.attr in _ENVIRON_ATTRS
        and isinstance(node.value, ast.Name)
        and node.value.id in os_names
    )


def _is_getenv(node: ast.expr, os_names: set[str], getenv_names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in getenv_names
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "getenv"
        and isinstance(node.value, ast.Name)
        and node.value.id in os_names
    )


def _environ_like(value: ast.expr, os_names: set[str], environ_names: set[str]) -> bool:
    """Whether ``value`` evaluates to an ``os.environ``-like mapping."""
    if _is_environ(value, os_names, environ_names):
        return True
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "dict"
        and len(value.args) == 1
        and _is_environ(value.args[0], os_names, environ_names)
    ):
        return True
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "copy"
        and _is_environ(value.func.value, os_names, environ_names)
    )


def _resolve_aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Expand simple aliases until nothing changes.

    Recognises ``get = os.getenv`` and ``env = os.environ`` plus
    ``env = dict(os.environ)`` and ``env = os.environ.copy()``.
    """
    os_names, environ_names, getenv_names = _os_aliases(tree)
    if not os_names and not environ_names and not getenv_names:
        # A snippet without ``import os`` may still show ``os.getenv(...)`` usage.
        os_names = {"os"}
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
                value = node.value
            else:
                continue
            if _is_getenv(value, os_names, getenv_names):
                target_set = getenv_names
            elif _environ_like(value, os_names, environ_names):
                target_set = environ_names
            else:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in target_set:
                    target_set.add(target.id)
                    changed = True
    return os_names, environ_names, getenv_names


def _python_reads(tree: ast.AST) -> list[tuple[str, ast.expr]]:
    """Return ``(variable, key_node)`` for every static env read in ``tree``."""
    os_names, environ_names, getenv_names = _resolve_aliases(tree)
    found: list[tuple[int, int, str, ast.expr]] = []
    for node in ast.walk(tree):
        key_node: ast.expr | None = None
        if isinstance(node, ast.Subscript):
            if _is_environ(node.value, os_names, environ_names):
                key_node = node.slice
        elif isinstance(node, ast.Call):
            func = node.func
            if _is_getenv(func, os_names, getenv_names):
                key_node = _argument(node, 0, _NAME_KEYWORDS)
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in _MAPPING_READS
                and _is_environ(func.value, os_names, environ_names)
            ):
                key_node = _argument(node, 0, _MAPPING_READS[func.attr])
            elif (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and _is_environ(node.args[0], os_names, environ_names)
            ):
                key_node = node.args[1]
        if key_node is None:
            continue
        name = _literal_string(key_node) or _literal_bytes(key_node)
        if name is None:
            continue
        found.append((int(key_node.lineno), int(key_node.col_offset), name, key_node))
    found.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(name, key_node) for _, _, name, key_node in found]


def _scan_python_source(source: str) -> list[tuple[str, int, int]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    return [
        (name, int(key_node.lineno), int(key_node.col_offset) + 1)
        for name, key_node in _python_reads(tree)
    ]


def _scan_notebook(text: str) -> list[tuple[str, int, int]]:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    cells = data.get("cells") if isinstance(data, Mapping) else None
    if not isinstance(cells, list):
        return []
    reads: list[tuple[str, int, int]] = []
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        source = cell.get("source")
        if isinstance(source, list):
            source = "".join(part for part in source if isinstance(part, str))
        if isinstance(source, str):
            reads.extend(_scan_python_source(source))
    return reads


# ---------------------------------------------------------------------------
# Regex-scanned sources


def _blank_line_comments(source: str) -> str:
    """Replace ``//`` comments and quoted string interiors in Rust/Go with spaces.

    Offsets and newlines are preserved, so a call inside a comment or string
    never matches the read patterns.
    """
    out: list[str] = []
    for line in source.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        quote: str | None = None
        index = 0
        while index < len(body):
            char = body[index]
            if quote is not None:
                if char == "\\" and index + 1 < len(body):
                    out.append("  ")
                    index += 2
                    continue
                if char == quote:
                    out.append(char)
                    quote = None
                else:
                    out.append(" ")
                index += 1
                continue
            if char in "\"'`":
                quote = char
                out.append(char)
                index += 1
                continue
            if body.startswith("//", index):
                out.append(" " * (len(body) - index))
                break
            out.append(char)
            index += 1
        out.append(ending)
    return "".join(out)


def _offset_line_column(text: str, offset: int) -> tuple[int, int]:
    line = text.count("\n", 0, offset) + 1
    last = text.rfind("\n", 0, offset)
    return line, offset - last


_JS_PATTERNS: tuple[tuple[re.Pattern[str], tuple[int, ...]], ...] = (
    (_JS_DOT_READ, (1,)),
    (_JS_BRACKET_READ, (1,)),
    (_JS_QUOTED_OBJECT_READ, (2, 3)),
)


def _inside_js_literal(text: str, offset: int) -> bool:
    """Whether ``offset`` sits inside a JavaScript string literal or a comment."""
    index = 0
    quote: str | None = None
    length = len(text)
    while index < offset and index < length:
        char = text[index]
        if quote is not None:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"`":
            quote = char
            index += 1
            continue
        if text.startswith("//", index):
            newline = text.find("\n", index)
            if newline < 0 or newline >= offset:
                return True
            index = newline + 1
            continue
        if text.startswith("/*", index):
            close = text.find("*/", index + 2)
            if close < 0 or close + 2 > offset:
                return True
            index = close + 2
            continue
        index += 1
    return quote is not None


def _scan_js(text: str) -> list[tuple[str, int, int]]:
    found: list[tuple[int, str]] = []
    for pattern, groups in _JS_PATTERNS:
        for match in pattern.finditer(text):
            if _inside_js_literal(text, match.start()):
                continue
            group = next(index for index in groups if match.group(index) is not None)
            found.append((match.start(group), match.group(group)))
    found.sort(key=lambda item: item[0])
    return [(name, *_offset_line_column(text, offset)) for offset, name in found]


def _scan_json(text: str) -> list[tuple[str, int, int]]:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    reads: list[tuple[str, int, int]] = []
    stack: list[object] = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            for match in _SHELL_READ.finditer(item):
                value = next((group for group in match.groups() if group), None)
                if value:
                    reads.append((value, 0, 0))
        elif isinstance(item, Mapping):
            stack.extend(item.values())
        elif isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
            stack.extend(item)
    return reads


def _scan_other(text: str, path: str) -> list[tuple[str, int, int]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return _scan_json(text)
    cleaned = _blank_line_comments(text)
    pattern = _RUST_READ if suffix == ".rs" else _GO_READ
    reads: list[tuple[str, int, int]] = []
    for match in pattern.finditer(text):
        offset = match.start(1)
        if cleaned[match.start() : offset] != text[match.start() : offset]:
            # The call sits inside a comment or a string literal.
            continue
        line, column = _offset_line_column(cleaned, offset)
        reads.append((match.group(1), line, column))
    return reads


def _scan_file(path: str, text: str) -> list[tuple[str, int, int]]:
    """Return ``(variable, line, column)`` reads for one file."""
    suffix = Path(path).suffix.lower()
    if suffix in _PYTHON_SUFFIXES:
        return _scan_python_source(text)
    if suffix == ".ipynb":
        return _scan_notebook(text)
    if suffix in _JS_SUFFIXES:
        return _scan_js(text)
    if suffix in _OTHER_SUFFIXES:
        return _scan_other(text, path)
    return []


def findEnvVarReads(source: str, path: str = "<string>") -> tuple[str, ...]:
    """Return the sorted, unique variable names read in one source string.

    ``path`` selects the scanner by suffix: ``.py`` for Python, ``.js``/``.ts``
    and friends for JavaScript, ``.rs`` for Rust, ``.go`` for Go and ``.json``
    for JSON strings scanned as shell snippets.  Unknown suffixes and sources
    that cannot be parsed yield no names.
    """
    return tuple(sorted({name for name, _, _ in _scan_file(path, source)}))


def _message(kind: str, variable: str, path: str, line: int, column: int) -> str:
    if kind == UNDECLARED_READ:
        return f"env variable {variable!r} is read at {path}:{line}:{column} but not declared in the contract"
    return f"env variable {variable!r} is declared in the contract but never read"


def checkEnvVarContract(contract: object, files: object) -> list[EnvVarFinding]:
    """Compare env reads found in ``files`` with the declared env ``contract``.

    Args:
        contract: A mapping of variable names to declaration metadata, or an
            iterable of names / ``{"name": ..., "required": ...}`` mappings.
            See the module docstring for the accepted forms.
        files: A mapping of repository-relative path to file text (a string,
            a sequence of lines, bytes, a mapping with ``text``/``content``/
            ``source``, or ``None``/``"<file>"`` to read the key's path on
            disk), or a directory path to walk.

    Returns:
        A list of :class:`EnvVarFinding` sorted by kind
        (:data:`UNDECLARED_READ` before :data:`UNUSED_DECLARATION`), variable
        name, path, line and column.

    Raises:
        TypeError: When ``contract`` is not a mapping or iterable of
            declarations or a declaration is malformed, or ``files`` is not a
            mapping or path, a key is not a string, or file content has an
            unsupported type.
        ValueError: When a variable name is empty or unusable, or a
            declaration mapping has no ``name``.
    """
    declared, required = _declarations(contract)
    found: dict[tuple[str, str, str, int, int], EnvVarFinding] = {}
    read_names: set[str] = set()
    for path, text in _iter_files(files):
        for name, line, column in _scan_file(path, text):
            read_names.add(name)
            if name in declared:
                continue
            key = (UNDECLARED_READ, name, path, line, column)
            if key in found:
                continue
            found[key] = EnvVarFinding(
                UNDECLARED_READ,
                name,
                path,
                line,
                column,
                _message(UNDECLARED_READ, name, path, line, column),
            )
    for name in required:
        if name in read_names:
            continue
        key = (UNUSED_DECLARATION, name, "", 0, 0)
        found[key] = EnvVarFinding(
            UNUSED_DECLARATION,
            name,
            "",
            0,
            0,
            _message(UNUSED_DECLARATION, name, "", 0, 0),
        )

    return sorted(
        found.values(),
        key=lambda finding: (
            _KIND_ORDER[finding.kind],
            finding.variable,
            finding.path,
            finding.line,
            finding.column,
        ),
    )


# Snake-case alias for call sites that do not use the advertised camelCase name.
check_env_var_contract = checkEnvVarContract
