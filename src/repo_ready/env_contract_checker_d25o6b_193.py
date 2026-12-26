"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`check_env_contract` takes the text of a
``.env.example`` template and a candidate mapping of runtime variables and
returns a :class:`ContractResult` with sorted :class:`ContractFinding` records.

Template
--------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  The first definition of a
key wins; later duplicates are ignored.

An inline annotation of the form ``# type: T`` (after the value) declares the
expected type of the variable, where ``T`` is one of:

- ``int``: a signed decimal integer;
- ``bool``: one of ``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``,
  ``off`` (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any non-empty text, and the value is always masked.

Without an annotation no type is checked.  Every documented key is required
unless its annotation also contains the word ``optional``, for example
``# type: int optional``.

Sensitive names
---------------
Variables whose name contains ``SECRET``, ``TOKEN``, ``PASSWORD``, ``PASSWD``,
``PRIVATE``, ``CREDENTIAL`` or ``API_KEY`` (case-insensitive) are sensitive,
as are ``secret``-typed variables.  Their values are never shown: every
finding carries ``shown`` set to :data:`MASK` instead of the raw value, and
messages never include values.

Findings
--------
Each finding has a ``kind`` (one of :data:`KINDS`), the ``variable`` concerned,
the ``line`` of the template (``0`` when the finding comes from the runtime
mapping only), a ``message`` and ``shown``.  Findings are sorted by kind in
:data:`KINDS` order, then variable and line.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractResult",
    "TemplateEntry",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Text shown in place of any sensitive value.
MASK = "********"

#: Annotation types accepted after ``# type:``.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
KINDS: tuple[str, ...] = (MALFORMED_LINE, MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_UNDOCUMENTED)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)((?:\s+[A-Za-z]+)*)\s*$")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "PRIVATE", "CREDENTIAL", "API_KEY")


@dataclass(frozen=True)
class TemplateEntry:
    """One documented variable from ``.env.example``."""

    name: str
    value: str
    line: int
    type: str | None
    optional: bool

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive_name(self.name) or self.type == "secret"


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; see the module docstring for the fields."""

    kind: str
    variable: str
    line: int
    message: str
    shown: str


@dataclass(frozen=True)
class ContractResult:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]
    documented: int
    checked: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` contains a sensitive marker."""
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


def mask_value(name: str, value: str, sensitive: bool) -> str:
    """Return ``value`` unless it is sensitive, in which case :data:`MASK`."""
    if sensitive or is_sensitive_name(name):
        return MASK
    return value


def _annotation(comment: str) -> tuple[str | None, bool, bool]:
    """Read an inline comment; return ``(type, optional, valid)``.

    A comment that is not a ``# type:`` annotation yields ``(None, False, True)``.
    """
    match = re.fullmatch(r"#\s*type:(.*)", comment.strip())
    if match is None:
        return None, False, True
    words = match.group(1).split()
    if not words or words[0] not in TYPES:
        return None, False, False
    rest = words[1:]
    if rest and rest != ["optional"]:
        return None, False, False
    return words[0], bool(rest), True


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)`` for the text after ``=``; ``None`` if malformed."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    parts = re.split(r"\s#", raw, maxsplit=1)
    value = parts[0].strip()
    comment = "#" + parts[1] if len(parts) == 2 else ""
    return value, comment.strip()


def parse_env_example(text: str) -> tuple[dict[str, TemplateEntry], tuple[ContractFinding, ...]]:
    """Parse ``.env.example`` text into documented entries and malformed-line findings.

    The first definition of a key wins.  Malformed lines and unknown or
    badly formed ``# type:`` annotations produce ``malformed_line`` findings.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    findings: list[ContractFinding] = []
    for number, line in enumerate(text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        split = _split_value(match.group(2)) if match else None
        if match is None or split is None:
            findings.append(
                ContractFinding(
                    MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment", ""
                )
            )
            continue
        value, comment = split
        var_type, optional, valid = _annotation(comment)
        if not valid:
            findings.append(
                ContractFinding(
                    MALFORMED_LINE,
                    "",
                    number,
                    f"line {number} has an invalid type annotation; expected one of {', '.join(TYPES)}",
                    "",
                )
            )
            continue
        name = match.group(1)
        if name in entries:
            continue
        entries[name] = TemplateEntry(name, value, number, var_type, optional)
    return entries, tuple(findings)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[dict[str, TemplateEntry], tuple[ContractFinding, ...]]:
    """Read the ``.env.example`` file at ``path`` and parse it with :func:`parse_env_example`.

    Raises :class:`OSError` when the file cannot be read and :class:`TypeError`
    when ``path`` is not a string or path-like object.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like object, got {type(path).__name__}")
    with open(path, encoding="utf-8-sig") as handle:
        return parse_env_example(handle.read())


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def _finding(kind: str, entry_name: str, line: int, message: str, shown: str) -> ContractFinding:
    return ContractFinding(kind, entry_name, line, message, shown)


def check_env_contract(envExampleText: str, runtime: Mapping[str, str]) -> ContractResult:
    """Compare a runtime environment mapping with the ``.env.example`` contract.

    Reports missing required variables, runtime variables the template does not
    document, values that do not match their annotated type, and malformed
    template lines.  Sensitive values are reported only as :data:`MASK`.

    Raises :class:`TypeError` when the template is not text, ``runtime`` is not
    a mapping, or a runtime key or value is not a string.
    """
    if not isinstance(runtime, Mapping):
        raise TypeError(f"runtime must be a mapping, got {type(runtime).__name__}")
    for key, value in runtime.items():
        if not isinstance(key, str):
            raise TypeError(f"runtime key must be a string, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"runtime value of {key} must be a string, got {type(value).__name__}")
    entries, malformed = parse_env_example(envExampleText)
    findings: list[ContractFinding] = list(malformed)
    checked = 0
    for name, entry in entries.items():
        if name not in runtime:
            if not entry.optional:
                findings.append(
                    _finding(
                        MISSING_REQUIRED,
                        name,
                        entry.line,
                        f"{name} is documented in .env.example but missing from the runtime environment",
                        "",
                    )
                )
            continue
        checked += 1
        value = runtime[name]
        if entry.type is not None and not _matches_type(value, entry.type):
            findings.append(
                _finding(
                    TYPE_MISMATCH,
                    name,
                    entry.line,
                    f"{name} is not a valid {entry.type} (expected by .env.example line {entry.line})",
                    mask_value(name, value, entry.sensitive),
                )
            )
    for name, value in runtime.items():
        if name not in entries:
            findings.append(
                _finding(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"{name} is set in the runtime environment but not documented in .env.example",
                    mask_value(name, value, False),
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable, finding.line))
    return ContractResult(tuple(findings), len(entries), checked)
