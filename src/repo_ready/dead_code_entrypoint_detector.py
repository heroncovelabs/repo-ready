"""Detect declared console scripts and module entrypoints that nothing references.

``detectDeadCodeEntrypoints(entrypoints, files)`` is a pure, offline,
standard-library static analysis.  It takes the entrypoints a repository
declares and a mapping of repository-relative POSIX paths to file contents,
and returns one :class:`EntrypointFinding` per declared entrypoint carrying
the evidence gathered while searching for references.  Nothing is imported,
parsed with :mod:`ast` or executed, and results depend only on the supplied
arguments.

Declarations
------------
``entrypoints`` is any iterable (never a bare string) of declarations.  A
declaration is:

* a target string: ``"module:attr"``, ``"module:attr.name"``,
  ``"module.attr.name"``, a plain module ``"module"``, or a repository path
  such as ``"src/pkg/cli.py"``;
* a ``"name = target"`` string, as written in a ``console_scripts`` section;
* a mapping with ``"target"`` and optionally ``"name"``, ``"source"`` (the
  manifest declaring it) and ``"kind"``.

A dotted target splits at the first ``:`` when present.  Without a colon the
longest dotted prefix naming a module present in ``files`` is the module and
the remaining segments are the attribute; when no prefix names a module the
whole target is the module and there is no attribute.  A file target refers to
the module defined by that file, and ``src/`` or ``lib/`` prefixes are ignored
when module names are matched.  Blank targets and targets with empty or invalid
segments (``"mod:"``, ``"mod:a..b"``, ``":attr"``, ``"mod:a:b"``) raise
``ValueError``.

Files and modules
-----------------
Paths are keyed as repository-relative POSIX paths (backslashes are accepted
and ``.`` segments collapse).  A Python path maps to a dotted module by
dropping a leading ``src`` or ``lib`` segment, treating ``__init__.py`` as its
package and the other ``*.py`` files by their stem (with ``-`` folded into
``_``).  A package entrypoint (``pkg/__init__.py``) is the module ``pkg``.

How a file references an entrypoint
-----------------------------------
Every file in ``files`` except the entrypoint's own module file(s) and its
declaration ``source`` is inspected.  Python files are read with comments and
string literals masked out for the code view; other files are read as text.
A file references the entrypoint when any of the following holds.

*Code*: in a Python file, the code (outside strings and comments) names the
entrypoint's module or its dotted target on identifier boundaries.  ``pkg.cli``
covers ``import pkg.cli``, ``import pkg.cli as cli``, ``from pkg.cli import
main``, ``from pkg.cli.main import f`` and ``pkg.cli.main``, and never matches
``pkg.client`` or ``pkg.cli_extra``.  A split import (``from pkg import cli``,
``from pkg import cli as c``, or a relative ``from . import cli`` /
``from .cli import main`` inside the package) counts as well, including when
line continuations or parentheses span several lines.  ``module.__main__`` is
a code reference for a package entrypoint.  A dotted target must be spelled
with its full attribute (``module.attr`` or ``module:attr``); naming only the
containing class of ``module:Class.attr`` is not enough.

*Text*: the console script ``name``, or the dotted target (``module:attr``,
``module.attr`` and the shortened ``short:attr`` without the leading package
segment) appears as a whole word in the *visible* part of a non-Python file
(Markdown, shell, text, a manifest), or in a Python string literal.  Test
files (under ``tests/`` or ``test/``, or named ``test_*.py`` / ``*_test.py``)
never count through text: a test that merely names the entrypoint is not a
caller.  Plain module targets use the module name itself as that text.

*Comment*: in a non-test Python file a whole-line comment names the entrypoint
in one of those forms (``# started via pkg.cli:main``).  Inline comments,
``noqa``-style directives and comments that only repeat a module without its
target are not references.

*Command*: a line invokes it as a command: ``python -m module`` (also
``python -m module attr`` and, for an attribute target, ``python -m
module.attr`` or ``module:attr``), and ``python -m module.__main__`` for a
package entrypoint.  Words may be quoted or separated by commas, as in a
Python string argument list.  A command invocation runs the module, so it
is evidence only for a module or attribute target, never for a differently
named console script declared against the same module.

A manifest line of the form ``name = "target"`` repeats a console script
declaration; its quoted target is removed before the rest of the file is
read, and a line that is nothing but the declaration is never a reference.

Findings
--------
Each :class:`EntrypointFinding` records ``name`` (console script name or
``None``), ``target``, ``source``, ``kind`` (``"console_script"`` when a name
is declared, otherwise ``"module"``), the resolved ``module`` and
``attribute`` (``None`` when the target has none), every file inspected
(``searched_files``), the sorted subset that referenced it (``references``) and
``dead`` (``True`` exactly when ``references`` is empty).  Paths are POSIX,
lists are sorted and findings are ordered by ``(module, attribute, name,
target, kind, source)``.

Errors
------
``TypeError`` for a non-mapping ``files``, non-string paths, content that is
neither ``str`` nor ``bytes``, a declaration that is neither string nor
mapping, a mapping without a string ``"target"``, or non-string
``"name"``/``"source"``/``"kind"`` metadata.  ``ValueError`` for a path that
is not repository-relative or a malformed target.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["EntrypointFinding", "detectDeadCodeEntrypoints"]

_SOURCE_PREFIXES = ("src", "lib")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_TEST_FILE = re.compile(r"(?:test_.*|.*_test)\.py")
_IDENTIFIER = r"[A-Za-z0-9_]"
_MANIFEST_SUFFIXES = (".toml", ".cfg", ".ini", ".json", ".yaml", ".yml")
_PYTHON_SUFFIXES = (".py", ".pyi")
_MODULE_FLAG = re.compile(r"""(?:^|[\s;|&(`"'])-m[\s"'`,]+""")
_PIECE_SPLIT = re.compile(r"""[\s"'`,;|&)\]]+""")
_SKIP_COMMENT_PREFIXES = ("noqa", "type:", "pragma", "mypy:", "ruff:", "fmt:")


@dataclass(frozen=True)
class EntrypointFinding:
    """One declared entrypoint with the evidence found for it.

    ``searched_files`` is every file inspected for this entrypoint and
    ``references`` the sorted subset of those that named it; ``dead`` is
    ``True`` exactly when ``references`` is empty.  ``name``, ``source`` and
    ``kind`` reflect the declaration, while ``module`` and ``attribute``
    (``None`` when the target names none) are the resolved target.
    """

    name: str | None
    target: str
    module: str
    attribute: str | None
    kind: str
    source: str | None
    searched_files: tuple[str, ...]
    references: tuple[str, ...]
    dead: bool

    @property
    def entrypoint(self) -> str:
        """The resolved target as ``module:attr``, or ``module``."""
        return f"{self.module}:{self.attribute}" if self.attribute else self.module

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "module": self.module,
            "attribute": self.attribute,
            "kind": self.kind,
            "source": self.source,
            "searched_files": list(self.searched_files),
            "references": list(self.references),
            "dead": self.dead,
        }


@dataclass(frozen=True)
class _Declared:
    """A validated declaration resolved against the module index."""

    name: str | None
    target: str
    module: str
    attribute: str | None
    kind: str
    source: str | None
    own_files: frozenset[str]
    package: bool
    file_target: bool


@dataclass(frozen=True)
class _Text:
    """One file's text in the views the reference checks read."""

    path: str
    lines: tuple[str, ...]
    code_lines: tuple[str, ...]
    plain_lines: tuple[str, ...]
    literals: tuple[str, ...]
    code_tokens: frozenset[str]
    is_test: bool
    is_manifest: bool
    is_python: bool


def detectDeadCodeEntrypoints(
    entrypoints: Iterable[str | Mapping[str, Any]],
    files: Mapping[str | os.PathLike[str], str | bytes],
) -> list[EntrypointFinding]:
    """Return sorted findings for the declared ``entrypoints`` in ``files``.

    See the module docstring for accepted declarations, what counts as a
    reference and the evidence carried by each finding.

    Raises:
        TypeError: ``files`` is not a mapping, a path or content has the
            wrong type, or an entrypoint declaration is malformed.
        ValueError: a file path is not repository-relative or an entrypoint
            target is malformed.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    texts: dict[str, _Text] = {}
    for raw_path, content in files.items():
        if not isinstance(raw_path, str):
            raise TypeError(
                f"file paths must be strings, got {type(raw_path).__name__}"
            )
        path = _normalize_path(raw_path)
        if not isinstance(content, (str, bytes)):
            raise TypeError(
                f"content for {raw_path!r} must be str or bytes, got {type(content).__name__}"
            )
        text = (
            content
            if isinstance(content, str)
            else content.decode("utf-8", "replace")
        )
        if text.startswith("\ufeff"):
            text = text[1:]
        texts[path] = _prepare(path, text)

    module_index = _module_index(texts)
    declared = _parse_declarations(entrypoints, texts, module_index)
    all_paths = tuple(sorted(texts))

    findings: list[EntrypointFinding] = []
    for entry in declared:
        searched = tuple(path for path in all_paths if path not in entry.own_files)
        references = tuple(
            path for path in searched if _references(texts[path], entry)
        )
        findings.append(
            EntrypointFinding(
                name=entry.name,
                target=entry.target,
                module=entry.module,
                attribute=entry.attribute,
                kind=entry.kind,
                source=entry.source,
                searched_files=searched,
                references=references,
                dead=not references,
            )
        )
    findings.sort(
        key=lambda item: (
            item.module,
            item.attribute or "",
            item.name or "",
            item.target,
            item.kind,
            item.source or "",
        )
    )
    return findings


def _normalize_path(path: str) -> str:
    """Return ``path`` as a clean repository-relative POSIX path."""
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    normalized = posixpath.normpath(cleaned) if cleaned else ""
    if (
        not normalized
        or normalized in (".", "..")
        or normalized.startswith("/")
        or normalized.startswith("../")
        or normalized.endswith("/..")
    ):
        raise ValueError(f"file path must be repository-relative: {path!r}")
    return normalized


def _prepare(path: str, text: str) -> _Text:
    """Split one file's text into the views the reference checks read."""
    lines = tuple(text.splitlines())
    lower = path.lower()
    is_python = lower.endswith(_PYTHON_SUFFIXES)
    is_manifest = lower.endswith(_MANIFEST_SUFFIXES)
    if is_python:
        code_lines, visible, literals = _scan_python(text)
        plain = [_unquoted(line) for line in visible]
    else:
        code_lines = list(lines)
        visible = list(lines)
        literals = []
        plain = []
        for line in lines:
            # Manifests (pyproject.toml, setup.cfg, note = "target") and
            # other files may repeat a declaration on a name = target line;
            # that declaration is not prose evidence, so drop it from the
            # views (both the quoted literal and the plain line).
            cleaned = _without_declaration_value(line)
            literals.extend(_plain_literals(cleaned))
            plain.append(_unquoted(cleaned))
    parts = path.split("/")
    is_test = (
        "tests" in parts[:-1]
        or "test" in parts[:-1]
        or _TEST_FILE.fullmatch(parts[-1]) is not None
    )
    return _Text(
        path=path,
        lines=lines,
        code_lines=tuple(code_lines),
        plain_lines=tuple(plain),
        literals=tuple(literals),
        code_tokens=frozenset(_DOTTED.findall("\n".join(code_lines))),
        is_test=is_test,
        is_manifest=is_manifest,
        is_python=is_python,
    )


def _without_declaration_value(line: str) -> str:
    """Blank the quoted target of a ``name = "module:attr"`` manifest line.

    A manifest that declares a console script repeats the entrypoint's own
    target; reading that declaration as prose would make every declaring
    manifest look like a caller.  Only the quoted value is removed, so other
    mentions on the same line (or elsewhere in the file) still count.
    """
    stripped = line.strip()
    if "=" not in stripped:
        return line
    _, _, right = stripped.partition("=")
    value = right.strip().rstrip(",")
    if (
        len(value) >= 2
        and value[0] in "\"'`"
        and value[-1] == value[0]
        and _is_target_literal(value[1:-1])
    ):
        return line.replace(value, " ").replace(value + ",", " ")
    return line


def _is_target_literal(text: str) -> bool:
    """Return whether ``text`` looks like a ``module:attr`` entrypoint target."""
    if not text or " " in text:
        return False
    if ":" in text:
        module, _, attribute = text.partition(":")
        return bool(
            _DOTTED.fullmatch(module)
            and _DOTTED.fullmatch(attribute)
        )
    return bool(_DOTTED.fullmatch(text))


def _scan_python(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split Python source into code lines, visible lines and literals.

    A small state machine (not an interpreter) walks the text once: single
    and triple quoted strings and ``#`` comments are recognised so string
    content never leaks into code, and a multi-line string is removed whole
    so a docstring's contents never look like code.  Comment text is dropped
    from the visible view.
    """
    code: list[str] = []
    code_line: list[str] = []
    visible: list[str] = []
    line_visible: list[str] = []
    literals: list[str] = []
    index = 0
    length = len(text)

    def finish_line() -> None:
        nonlocal code_line, line_visible
        code.append("".join(code_line))
        visible.append("".join(line_visible))
        code_line = []
        line_visible = []

    while index < length:
        char = text[index]
        if char == "\n":
            finish_line()
            index += 1
            continue
        if char == "#":
            newline = text.find("\n", index)
            index = length if newline == -1 else newline
            continue
        if char in ("'", '"'):
            quote_len = 3 if text.startswith(char * 3, index) else 1
            end = _literal_end(text, index)
            if end is not None:
                literals.append(text[index + quote_len : end - quote_len])
                code_line.append(" ")
                for _ in range(text.count("\n", index, end)):
                    finish_line()
                index = end
                continue
        code_line.append(char)
        line_visible.append(char)
        index += 1
    if code_line or line_visible:
        finish_line()
    return code, visible, literals


def _plain_literals(line: str) -> list[str]:
    """Return quoted spans (``'``, ``"`` or backticks) of a non-Python line."""
    literals: list[str] = []
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if char in ("'", '"', "`"):
            end = line.find(char, index + 1)
            if end == -1:
                index += 1
                continue
            literals.append(line[index + 1 : end])
            index = end + 1
            continue
        index += 1
    return literals


def _unquoted(line: str) -> str:
    """Replace quotes by spaces so ``pkg.cli:main`` in prose can be matched."""
    return line.replace("'", " ").replace('"', " ").replace("`", " ")


def _literal_end(text: str, start: int) -> int | None:
    """Return the index just past the string literal starting at ``start``."""
    quote = text[start]
    quote_len = 3 if text.startswith(quote * 3, start) else 1
    delimiter = quote * quote_len
    index = start + quote_len
    length = len(text)
    while index < length:
        if text[index] == "\\":
            index += 2
            continue
        if text.startswith(delimiter, index):
            return index + quote_len
        if quote_len == 1 and text[index] == "\n":
            return None
        index += 1
    return None


def _module_index(texts: Mapping[str, _Text]) -> dict[str, tuple[str, bool]]:
    """Map dotted module names to ``(path, is_package)`` for every file.

    A ``src`` or ``lib`` directory segment starts the module path, wherever
    it appears (``packages/a/src/a/cli.py`` is ``a.cli``); without one the
    path is read from the repository root.  Both spellings are indexed when
    they differ so a target naming either layout resolves.
    """
    index: dict[str, tuple[str, bool]] = {}
    for path in sorted(texts):
        parts = [part for part in path.split("/") if part not in ("", ".")]
        if not parts or not parts[-1].endswith(".py"):
            continue
        package = parts[-1] == "__init__.py"
        starts = [0]
        for position, part in enumerate(parts[:-1]):
            if part in _SOURCE_PREFIXES:
                starts.append(position + 1)
        for start in reversed(starts):
            remaining = parts[start:-1]
            if not package:
                remaining = [*remaining, parts[-1][: -len(".py")].replace("-", "_")]
            remaining = [part.replace("-", "_") for part in remaining]
            if remaining and all(_DOTTED.fullmatch(part) for part in remaining):
                index.setdefault(".".join(remaining), (path, package))
    return index


def _parse_declarations(
    entrypoints: Iterable[str | Mapping[str, Any]],
    texts: Mapping[str, _Text],
    module_index: Mapping[str, tuple[str, bool]],
) -> list[_Declared]:
    if isinstance(entrypoints, (str, bytes, bytearray)):
        raise TypeError("entrypoints must be an iterable of declarations, not a string")
    if isinstance(entrypoints, Mapping):
        raise TypeError("entrypoints must be an iterable of declarations, not a mapping")
    try:
        iterator = iter(entrypoints)
    except TypeError as exc:
        raise TypeError("entrypoints must be an iterable of declarations") from exc
    return [_parse_one(item, texts, module_index) for item in iterator]


def _parse_one(
    item: str | Mapping[str, Any],
    texts: Mapping[str, _Text],
    module_index: Mapping[str, tuple[str, bool]],
) -> _Declared:
    name: str | None = None
    source: str | None = None
    kind: str | None = None
    if isinstance(item, str):
        raw_target = item.strip()
        if not raw_target:
            raise ValueError("entrypoint target must not be blank")
        if "=" in raw_target:
            left, _, right = raw_target.partition("=")
            left, right = left.strip(), right.strip()
            if not left or not right or ":" in left or "/" in left:
                raise ValueError(f"malformed entrypoint declaration: {item!r}")
            name, raw_target = left, right
    elif isinstance(item, Mapping):
        if "target" not in item or item["target"] is None:
            raise TypeError("mapping entrypoint must carry a string 'target'")
        target_value = item["target"]
        if not isinstance(target_value, str):
            raise TypeError(
                f"entrypoint 'target' must be a string, got {type(target_value).__name__}"
            )
        raw_target = target_value.strip()
        name = _optional_text(item, "name")
        source = _optional_text(item, "source")
        kind = _optional_text(item, "kind")
    else:
        raise TypeError(
            f"entrypoint must be a string or mapping, got {type(item).__name__}"
        )
    if not raw_target:
        raise ValueError("entrypoint target must not be blank")
    if name is not None:
        name = name.strip() or None
    if source is not None:
        source = _normalize_path(source) if source.strip() else None
    if kind is not None:
        kind = kind.strip() or None
    resolved_kind = kind or ("console_script" if name is not None else "module")

    file_target = _is_file_target(raw_target)
    if file_target:
        module, own_paths, package = _resolve_file_target(raw_target, texts)
        attribute = None
    else:
        module, attribute = _resolve_dotted_target(raw_target, module_index)
        package = module_index.get(module, ("", False))[1]
        own = list(_module_paths(module, module_index))
        if attribute is not None:
            own.extend(_module_paths(f"{module}.{attribute}", module_index))
        own_paths = tuple(own)
    own_files = set(own_paths)
    if source is not None:
        own_files.add(source)
    return _Declared(
        name=name,
        target=raw_target,
        module=module,
        attribute=attribute,
        kind=resolved_kind,
        source=source,
        own_files=frozenset(path for path in own_files if path in texts),
        package=package,
        file_target=file_target,
    )


def _optional_text(item: Mapping[str, Any], key: str) -> str | None:
    if key not in item or item[key] is None:
        return None
    value = item[key]
    if not isinstance(value, str):
        raise TypeError(
            f"entrypoint {key!r} must be a string, got {type(value).__name__}"
        )
    return value


def _is_file_target(raw: str) -> bool:
    return raw.endswith(".py") or "/" in raw or "\\" in raw


def _resolve_dotted_target(
    raw: str, module_index: Mapping[str, tuple[str, bool]]
) -> tuple[str, str | None]:
    """Split a dotted target into ``(module, attribute)``."""
    if ":" in raw:
        head, _, tail = raw.partition(":")
        if ":" in tail:
            raise ValueError(f"entrypoint target has more than one ':': {raw!r}")
        if not head.strip() or not tail.strip():
            raise ValueError(f"entrypoint target has an empty segment: {raw!r}")
        return _check_dotted(head, raw), _check_dotted(tail, raw)
    cleaned = _check_dotted(raw, raw)
    parts = cleaned.split(".")
    for cut in range(len(parts), 0, -1):
        module = ".".join(parts[:cut])
        if module in module_index:
            return module, ".".join(parts[cut:]) or None
    return cleaned, None


def _check_dotted(value: str, raw: str) -> str:
    cleaned = value.strip()
    if not cleaned or not _DOTTED.fullmatch(cleaned):
        raise ValueError(f"entrypoint target is not a valid dotted name: {raw!r}")
    return cleaned


def _resolve_file_target(
    raw: str, texts: Mapping[str, _Text]
) -> tuple[str, tuple[str, ...], bool]:
    """Resolve a ``*.py`` file target to its module and existing paths."""
    cleaned = raw.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned.endswith(".py") or cleaned == ".py":
        raise ValueError(f"entrypoint file target must be a .py path: {raw!r}")
    if cleaned.startswith("/") or cleaned.startswith("../"):
        raise ValueError(
            f"entrypoint file target must be repository-relative: {raw!r}"
        )
    found: list[str] = []
    if cleaned in texts:
        found.append(cleaned)
    for prefix in _SOURCE_PREFIXES:
        if cleaned.startswith(prefix + "/"):
            candidate = cleaned[len(prefix) + 1 :]
            if candidate in texts and candidate not in found:
                found.append(candidate)
            tail = "/" + candidate
            found.extend(
                path
                for path in sorted(texts)
                if path.endswith(tail) and path not in found
            )
    module = _path_module(cleaned)
    if module is None:
        raise ValueError(f"entrypoint file target must name a module: {raw!r}")
    package = cleaned.endswith("/__init__.py") or cleaned == "__init__.py"
    return module, tuple(found), package


def _path_module(path: str) -> str | None:
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if not parts or not parts[-1].endswith(".py"):
        return None
    starts = [0]
    for position, part in enumerate(parts[:-1]):
        if position + 1 < len(parts) and part in _SOURCE_PREFIXES:
            starts.append(position + 1)
    # Prefer the spelling inside a src/lib source root, then the full path.
    for start in starts[1:] + starts[:1]:
        remaining = parts[start:-1]
        if parts[-1] != "__init__.py":
            remaining = [*remaining, parts[-1][: -len(".py")].replace("-", "_")]
        remaining = [part.replace("-", "_") for part in remaining]
        if remaining and all(_DOTTED.fullmatch(part) for part in remaining):
            return ".".join(remaining)
    return None


def _module_paths(
    module: str, module_index: Mapping[str, tuple[str, bool]]
) -> tuple[str, ...]:
    return (module_index[module][0],) if module in module_index else ()


def _references(file: _Text, entry: _Declared) -> bool:
    """Return ``True`` when ``file`` references ``entry``."""
    declaration_indexes = _declaration_lines(file, entry)
    if declaration_indexes:
        file = _mask_declaration_lines(file, entry, declaration_indexes)
    if _code_names_entry(file, entry):
        return True
    if not file.is_test and _text_names_entry(file, entry):
        return True
    if _invokes_command(file, entry):
        return True
    if not file.is_test and _comment_names_entry(file, entry):
        return True
    return False


def _declaration_lines(file: _Text, entry: _Declared) -> list[int]:
    """Return the line indexes in ``file`` that repeat ``entry``'s declaration.

    A manifest entry such as ``a-tool = "a.cli:main"`` both repeats the name
    and the target; those tokens are the declaration itself, so the rest of
    the file is checked only after masking them out.
    """
    indexes: list[int] = []
    if not file.is_manifest:
        return indexes
    for index, line in enumerate(file.lines):
        stripped = line.strip()
        if "=" not in stripped:
            continue
        left, _, right = stripped.partition("=")
        left = left.strip().strip("\"'`")
        right = right.strip().strip("\"'`").rstrip(",")
        if right != entry.target:
            continue
        if entry.name is None or left == entry.name:
            indexes.append(index)
    return indexes


def _mask_declaration_lines(
    file: _Text, entry: _Declared, indexes: list[int]
) -> _Text:
    """Return ``file`` with the declaration lines repeated by an entry blanked."""
    if not indexes:
        return file
    lines = list(file.lines)
    plain = list(file.plain_lines)
    code = list(file.code_lines)
    for index in indexes:
        lines[index] = ""
        plain[index] = ""
        code[index] = ""
    return _Text(
        path=file.path,
        lines=tuple(lines),
        code_lines=tuple(code),
        plain_lines=tuple(plain),
        literals=file.literals,
        code_tokens=file.code_tokens,
        is_test=file.is_test,
        is_manifest=file.is_manifest,
        is_python=file.is_python,
    )


def _code_names_entry(file: _Text, entry: _Declared) -> bool:
    """Return whether a Python file's code names ``entry``."""
    if not file.is_python:
        return False
    if any(form in file.code_tokens for form in _code_target_forms(entry)):
        return True
    return _line_imports_target(file, entry)


def _code_target_forms(entry: _Declared) -> tuple[str, ...]:
    """Return the dotted code spellings that refer to ``entry``."""
    forms = [entry.module]
    if entry.attribute:
        forms.append(f"{entry.module}.{entry.attribute}")
        forms.append(f"{entry.module}:{entry.attribute}")
    if entry.package:
        forms.append(f"{entry.module}.__main__")
    return tuple(forms)


def _line_imports_target(file: _Text, entry: _Declared) -> bool:
    """Return whether a code line imports ``entry`` in a split form.

    ``from pkg import cli`` imports ``pkg.cli`` without ever spelling that
    dotted name, and ``from pkg import cli as c`` does the same; a
    ``from . import cli`` or ``from .cli import main`` inside ``pkg``
    resolves against the importing module's package (the file's directory).
    ``from pkg.cli import main`` also counts for an attribute target whose
    first attribute segment is ``main``.
    """
    module = entry.module
    head, _, tail = module.rpartition(".")
    if not head:
        return False
    package = _file_package(file.path)
    names = {module}
    if entry.attribute:
        first = entry.attribute.split(".", 1)[0]
        names.add(first)
        names.add(f"{module}.{first}")
    for line in _statement_lines(file.code_lines):
        stripped = line.strip()
        if stripped.startswith("from "):
            source, _, rest = stripped[len("from ") :].partition(" import ")
            if not rest:
                continue
            source = source.strip()
            dots = len(source) - len(source.lstrip("."))
            if dots:
                base = _relative_base(package, dots)
                if base is None:
                    continue
                remainder = source.lstrip(".")
                resolved = f"{base}.{remainder}" if remainder else base
            else:
                resolved = source
            body = rest.strip().strip("()")
            for part in body.split(","):
                words = part.split()
                if not words:
                    continue
                imported = words[0]
                if imported == "*":
                    if resolved in (head, module):
                        return True
                    continue
                candidate = f"{resolved}.{imported}" if resolved else imported
                if candidate in names:
                    return True
        elif stripped.startswith("import "):
            for part in stripped[len("import ") :].split(","):
                words = part.split()
                if words and words[0] == module:
                    return True
    return False


def _statement_lines(code_lines: tuple[str, ...]) -> list[str]:
    """Join line continuations so an import split over lines is one line."""
    statements: list[str] = []
    pending = ""
    depth = 0
    for line in code_lines:
        stripped = line.strip()
        if pending:
            pending += " " + stripped
        else:
            pending = stripped
        depth += stripped.count("(") - stripped.count(")")
        if depth > 0 or pending.endswith("\\"):
            pending = pending.rstrip("\\")
            continue
        statements.append(pending)
        pending = ""
    if pending:
        statements.append(pending)
    return statements


def _file_package(path: str) -> str:
    """Return the package a Python file belongs to (its directory).

    A ``src``/``lib`` directory segment roots the package path wherever it
    appears; relative imports resolve against the same module names that
    :func:`_module_index` assigns.
    """
    parts = path.split("/")
    dir_parts = parts[:-1]
    for position, part in enumerate(dir_parts):
        if part in _SOURCE_PREFIXES:
            dir_parts = dir_parts[position + 1 :]
            break
    return ".".join(part.replace("-", "_") for part in dir_parts)


def _relative_base(package: str, dots: int) -> str | None:
    """Resolve ``dots`` leading relative-import dots against ``package``."""
    parts = package.split(".") if package else []
    climb = dots - 1
    if climb > len(parts):
        return None
    if climb:
        parts = parts[: len(parts) - climb]
    return ".".join(parts)


def _text_names_entry(file: _Text, entry: _Declared) -> bool:
    """Return whether visible text or a literal names the entrypoint."""
    forms = _text_forms(entry)
    if not forms:
        return False
    for literal in file.literals:
        if any(_word_in(form, literal) for form in forms):
            return True
    if file.is_python:
        return False
    for line in file.plain_lines:
        if any(_word_in(form, line) for form in forms):
            return True
    return False


def _text_forms(entry: _Declared) -> tuple[str, ...]:
    """Return the name/target spellings that visible text may carry."""
    forms: list[str] = []
    if entry.name:
        forms.append(entry.name)
    if entry.attribute:
        forms.extend(_attribute_forms(entry))
    elif not entry.file_target:
        forms.append(entry.module)
    return tuple(dict.fromkeys(forms))


def _attribute_forms(entry: _Declared) -> list[str]:
    forms = [
        f"{entry.module}:{entry.attribute}",
        f"{entry.module}.{entry.attribute}",
    ]
    short = _short_module(entry.module)
    if short != entry.module:
        forms.append(f"{short}:{entry.attribute}")
        forms.append(f"{short}.{entry.attribute}")
    if "." in short:
        leaf = short.rsplit(".", 1)[-1]
        forms.append(f"{leaf}:{entry.attribute}")
    return forms


def _short_module(module: str) -> str:
    """Drop a leading package segment: ``pkg.cli`` -> ``cli``."""
    _, _, rest = module.partition(".")
    return rest or module


def _comment_names_entry(file: _Text, entry: _Declared) -> bool:
    """Return whether a whole-line Python comment names the entrypoint.

    A bare console script name on its own in a comment (``# pkg-tool``) is
    treated as noise; the comment must also carry the entrypoint's module
    or its dotted target, as in ``# pkg-tool: pkg.cli:main``.
    """
    if not file.is_python:
        return False
    forms = _comment_forms(entry)
    if not forms:
        return False
    for line in _python_comment_lines(file):
        if not any(_word_in(form, line) for form in forms):
            continue
        if entry.name and entry.name in forms:
            module_forms = [f for f in forms if f != entry.name]
            if not any(_word_in(form, line) for form in module_forms):
                continue
        return True
    return False


def _python_comment_lines(file: _Text) -> list[str]:
    """Return the text of each ``#`` comment that starts a line.

    A ``#`` line inside a multi-line string literal is string content, not a
    comment, so triple-quoted regions are tracked and skipped.
    """
    comments: list[str] = []
    in_string: str | None = None
    for line in file.lines:
        stripped = line.lstrip()
        if in_string is not None:
            if stripped.count(in_string) % 2 == 1:
                in_string = None
            continue
        if stripped.startswith("#"):
            comment = stripped.lstrip("#").strip()
            if comment and not comment.lower().startswith(_SKIP_COMMENT_PREFIXES):
                comments.append(comment)
            continue
        for quote in ('"""', "'''"):
            if stripped.count(quote) % 2 == 1:
                in_string = quote
                break
    return comments


def _comment_forms(entry: _Declared) -> tuple[str, ...]:
    forms = list(_text_forms(entry))
    if not forms and entry.module:
        forms.append(entry.module)
    return tuple(dict.fromkeys(forms))


def _word_in(word: str, text: str) -> bool:
    """Return whether ``word`` occurs in ``text`` without touching an identifier."""
    return (
        re.search(
            rf"(?<!{_IDENTIFIER}){re.escape(word)}(?!{_IDENTIFIER})", text
        )
        is not None
    )


def _invokes_command(file: _Text, entry: _Declared) -> bool:
    """Return whether a line invokes the entrypoint as a command.

    For Python sources the ``-m`` flag and the module word are read from the
    string literals on the line (``run(["python", "-m", "pkg.cli"])`` and
    ``"python -m pkg.cli"`` both work); for other files the raw line is read.
    A ``python -m module`` invocation is evidence for the module's entrypoint
    only: it runs the module, not a differently named console script.
    """
    module = entry.module
    attribute = entry.attribute
    if file.is_python:
        for line in file.lines:
            tokens = _python_line_tokens(line)
            if tokens and _tokens_invoke(tokens, module, attribute, entry):
                return True
        return False
    for line in file.lines:
        for match in _MODULE_FLAG.finditer(line):
            pieces = [
                piece for piece in _PIECE_SPLIT.split(line[match.end() :]) if piece
            ]
            if _module_flag_invokes(pieces, module, attribute, entry):
                return True
    return False


def _python_line_tokens(line: str) -> list[str]:
    """Return the pieces of every string literal on one Python line."""
    tokens: list[str] = []
    for literal in _scan_python(line)[2]:
        tokens.extend(part for part in _PIECE_SPLIT.split(literal) if part)
    return tokens


def _tokens_invoke(
    tokens: list[str], module: str, attribute: str | None, entry: _Declared
) -> bool:
    """Return whether ``tokens`` contain a ``python -m`` style invocation."""
    for index, token in enumerate(tokens):
        if token != "-m" or index + 1 >= len(tokens):
            continue
        if _module_flag_invokes(tokens[index + 1 :], module, attribute, entry):
            return True
    return False


def _module_flag_invokes(
    pieces: list[str], module: str, attribute: str | None, entry: _Declared
) -> bool:
    if not pieces:
        return False
    if entry.name is not None:
        # A named console script is invoked by its name, not by the module
        # it happens to be declared against.
        return False
    token = pieces[0]
    if entry.package and token == f"{module}.__main__":
        return True
    if attribute is not None:
        if token in (
            module,
            f"{module}.{attribute}",
            f"{module}:{attribute}",
        ):
            return True
        if token == module and len(pieces) > 1:
            return pieces[1] == attribute
        return False
    return token == module
