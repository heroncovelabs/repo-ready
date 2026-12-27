"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` reads the text of a
``.env.example`` file, honours inline type annotations of the form
``# type: int|bool|url|secret`` and compares the result with a candidate
mapping (for example ``os.environ``) to report:

- required keys that are missing from the candidate;
- extra keys that the template does not document;
- values that do not match the declared type.

Secret-annotated keys and keys whose names look sensitive (``*SECRET*``,
``*PASSWORD*``, ``*TOKEN*``, ``*KEY*``, ``*CREDENTIAL*``, ``*PRIVATE*``) are
masked: no diagnostic, message or ``repr`` ever contains their raw value.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  A trailing comment of the
form ``# type: <kind>`` (case-insensitive kind) sets the declared type of the
key.  Keys without an annotation are typed ``str``.  The first definition of a
key wins; later duplicates are reported as warnings.

Types
-----
``str`` (any text), ``int`` (optional sign and digits), ``bool``
(``true/false/1/0/yes/no/on/off``, case-insensitive), ``url`` (scheme and
network location required), ``secret`` (any text, always masked).

Results
-------
:class:`ContractReport` holds sorted :class:`Diagnostic` records and an
``ok`` flag that is ``True`` when there are no ``error`` diagnostics.
Empty values are treated as unset: a required key with an empty value in the
candidate counts as missing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_KINDS",
    "ContractReport",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Replacement text for every masked value.
MASK = "********"

#: Recognised annotation kinds, in documentation order.
TYPE_KINDS: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds.
MISSING_REQUIRED = "missing_required"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
DUPLICATE_KEY = "duplicate_key"
UNKNOWN_ANNOTATION = "unknown_annotation"

_KIND_ORDER = {
    MALFORMED_LINE: 0,
    UNKNOWN_ANNOTATION: 1,
    DUPLICATE_KEY: 2,
    MISSING_REQUIRED: 3,
    TYPE_MISMATCH: 4,
    EXTRA_KEY: 5,
}

ERROR = "error"
WARNING = "warning"

_SENSITIVE_MARKERS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


def mask_value(name: str, value: str | None, declared_type: str = "str") -> str | None:
    """Return the text that may be shown for ``value`` of variable ``name``.

    ``None`` stays ``None``.  Secret-typed or sensitive-named variables always
    return :data:`MASK`; other values are returned unchanged.
    """
    if value is None:
        return None
    if declared_type == "secret" or _is_sensitive(name):
        return MASK
    return value


def _is_sensitive(name: str) -> bool:
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


@dataclass(frozen=True)
class EnvEntry:
    """One parsed ``.env.example`` assignment.

    ``value`` is the unquoted text, ``declared_type`` the annotated type
    (``"str"`` when unannotated) and ``line`` the 1-based line number.
    """

    name: str
    value: str
    declared_type: str
    line: int

    @property
    def secret(self) -> bool:
        """Return ``True`` when the value must be masked in diagnostics."""
        return self.declared_type == "secret" or _is_sensitive(self.name)

    def __repr__(self) -> str:
        shown = MASK if self.secret else self.value
        return f"EnvEntry(name={self.name!r}, value={shown!r}, declared_type={self.declared_type!r}, line={self.line})"


@dataclass(frozen=True)
class Diagnostic:
    """One finding.  ``value`` is masked whenever the variable is secret."""

    kind: str
    severity: str
    variable: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...]
    documented: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when no diagnostic is an error."""
        return not any(d.severity == ERROR for d in self.diagnostics)


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)`` for the text after ``=``, or ``None`` if a quote is unterminated.

    Quoted values keep ``#`` characters; an unquoted value ends at the first
    `` #`` and the remainder is the comment (empty when absent).
    """
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    # A comment starts at a '#' that is at the start of the value or follows
    # whitespace; '80#http' keeps its '#' as part of the value.
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotation(comment: str) -> str | None:
    """Return the annotated kind text from a ``# type: <kind>`` comment, else ``None``."""
    match = _ANNOTATION_RE.fullmatch(comment)
    return match.group(1).lower() if match else None


def _matches_type(value: str, declared_type: str) -> bool:
    if declared_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if declared_type == "bool":
        return value.lower() in _BOOLEANS
    if declared_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def parse_env_example(text: str) -> tuple[tuple[EnvEntry, ...], tuple[Diagnostic, ...]]:
    """Parse ``.env.example`` text into entries and template diagnostics.

    Raises :class:`TypeError` when ``text`` is not a string.  Malformed lines,
    unknown annotations (treated as ``str``) and repeated keys (the first
    definition wins) are reported as diagnostics that never contain values.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: dict[str, EnvEntry] = {}
    diagnostics: list[Diagnostic] = []
    for number, line in enumerate(text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        split = _split_value(match.group(2)) if match else None
        if match is None or split is None:
            diagnostics.append(
                Diagnostic(MALFORMED_LINE, ERROR, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        if name in entries:
            diagnostics.append(
                Diagnostic(
                    DUPLICATE_KEY,
                    WARNING,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {entries[name].line} wins",
                )
            )
            continue
        value, comment = split
        declared_type = "str"
        kind = _annotation(comment)
        if kind is not None:
            if kind in TYPE_KINDS:
                declared_type = kind
            else:
                diagnostics.append(
                    Diagnostic(
                        UNKNOWN_ANNOTATION,
                        ERROR,
                        name,
                        number,
                        f"{name} has unknown type annotation on line {number}; expected one of {', '.join(TYPE_KINDS)}",
                    )
                )
        entries[name] = EnvEntry(name, value, declared_type, number)
    return tuple(entries.values()), tuple(diagnostics)


def parse_env_example_file(path: str | Path) -> tuple[tuple[EnvEntry, ...], tuple[Diagnostic, ...]]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` when ``path`` is neither a string nor a path, and
    :class:`OSError` (for example :class:`FileNotFoundError`) when it cannot be read.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or pathlib.Path, got {type(path).__name__}")
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(env_example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a ``.env.example`` template with a candidate runtime mapping.

    Every documented key is required: a missing or empty candidate value is a
    ``missing_required`` error.  A non-empty value that does not match its
    annotated type is a ``type_mismatch`` error.  Candidate keys absent from
    the template are ``extra_key`` warnings.  Secret and sensitive values are
    masked in every diagnostic.  Raises :class:`TypeError` for non-string
    template text or a candidate that is not a string-to-string mapping.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries, diagnostics = parse_env_example(env_example_text)
    diagnostics = list(diagnostics)
    documented = {entry.name for entry in entries}
    for entry in entries:
        raw = candidate.get(entry.name)
        if not raw:
            diagnostics.append(
                Diagnostic(
                    MISSING_REQUIRED,
                    ERROR,
                    entry.name,
                    entry.line,
                    f"{entry.name} is documented in .env.example but missing from the candidate",
                )
            )
            continue
        if not _matches_type(raw, entry.declared_type) and entry.declared_type != "secret":
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    ERROR,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.declared_type}",
                    mask_value(entry.name, raw, entry.declared_type),
                )
            )
    for name in sorted(candidate):
        if name not in documented:
            diagnostics.append(
                Diagnostic(
                    EXTRA_KEY,
                    WARNING,
                    name,
                    0,
                    f"{name} is set but not documented in .env.example",
                    mask_value(name, candidate[name]),
                )
            )
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.variable, d.line))
    return ContractReport(tuple(diagnostics), len(entries))
