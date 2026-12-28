"""Check a candidate environment against the contract in a ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvEntry` records; :func:`validate_env_contract`
compares a candidate mapping with those records and returns sorted
:class:`EnvFinding` records.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(double quotes honour ``\\"`` and ``\\\\`` escapes); an unquoted value ends at
a `` #`` inline comment.  An inline comment may carry an annotation:

- ``# type: int|bool|url|secret`` sets the declared type (default ``string``);
  an unknown type raises :class:`ValueError`;
- ``# optional`` marks the key as not required.  Every other key is required.

The first definition of a key wins.

Masking
-------
A value is secret when its type is ``secret`` or its name is sensitive
(contains ``PASSWORD``, ``PASSWD``, ``SECRET``, ``TOKEN``, ``PRIVATE_KEY``,
``API_KEY``, ``ACCESS_KEY`` or ``CREDENTIAL``).  Secret values are never shown:
every diagnostic renders them as :data:`MASK`.  Parse errors never quote the
template text.

Findings
--------
Each finding has a ``kind`` (one of :data:`KINDS`), the ``variable`` concerned
and a ``message``.  Findings are sorted by kind in :data:`KINDS` order, then
by variable and message.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvEntry",
    "EnvFinding",
    "mask_value",
    "parse_env_example",
    "validate_env_contract",
]

#: Supported declared types.
TYPES = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
KINDS = ("missing", "extra", "type_mismatch")

#: Replacement shown for every secret value in diagnostics.
MASK = "********"

_SENSITIVE_NAME = re.compile(
    r"PASSWORD|PASSWD|SECRET|TOKEN|PRIVATE_KEY|API_KEY|ACCESS_KEY|CREDENTIAL",
    re.IGNORECASE,
)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_INLINE_COMMENT = re.compile(r"(^|\s)#")
_ANNOTATION = re.compile(r"\btype:\s*([A-Za-z]*)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=VALUE`` declaration from a ``.env.example`` template."""

    name: str
    value: str
    type: str
    required: bool
    line: int

    @property
    def secret(self) -> bool:
        """True when the value must be masked in diagnostics."""
        return self.type == "secret" or _is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation.  ``message`` never reveals a secret value."""

    kind: str
    variable: str
    message: str


def _is_sensitive_name(name: str) -> bool:
    return _SENSITIVE_NAME.search(name) is not None


def mask_value(name: str, value: str, type_: str = "string") -> str:
    """Return ``value`` for display, or :data:`MASK` when it is secret."""
    if type_ == "secret" or _is_sensitive_name(name):
        return MASK
    return repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ('"', "'"):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while True:
            if i >= len(raw):
                raise ValueError(f"line {line_no}: unterminated quoted value")
            c = raw[i]
            if c == quote:
                break
            if quote == '"' and c == "\\" and i + 1 < len(raw):
                i += 1
                c = raw[i]
            chars.append(c)
            i += 1
        rest = raw[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = _INLINE_COMMENT.search(raw)
    if match is None:
        return raw.rstrip(), ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises :class:`TypeError` for a non-string ``text`` and :class:`ValueError`
    for a malformed line, an unterminated quote or an unknown ``type:``
    annotation.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, raw = match.group(1), match.group(2)
        value, comment = _split_value(raw, line_no)
        type_ = "string"
        annotation = _ANNOTATION.search(comment)
        if annotation is not None:
            type_ = annotation.group(1).lower()
            if type_ not in TYPES:
                raise ValueError(f"line {line_no}: unknown type annotation")
        required = _OPTIONAL.search(comment) is None
        if name not in entries:
            entries[name] = EnvEntry(name, value, type_, required, line_no)
    return entries


def _type_ok(type_: str, value: str) -> bool:
    if type_ == "int":
        return _INT.fullmatch(value) is not None
    if type_ == "bool":
        return value.lower() in _BOOL_WORDS
    if type_ == "url":
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.netloc)
    if type_ == "secret":
        return value != ""
    return True


def validate_env_contract(example_text: str, candidate: Mapping[str, str]) -> list[EnvFinding]:
    """Compare ``candidate`` with the contract declared in ``example_text``.

    Reports required keys that are absent (``missing``), keys that the
    template does not document (``extra``) and present values that do not
    match their declared type (``type_mismatch``).  Raises :class:`TypeError`
    when ``candidate`` is not a mapping or holds a non-string value.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    entries = parse_env_example(example_text)
    findings: list[EnvFinding] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {name} must be a str")
        if not _type_ok(entry.type, value):
            shown = mask_value(name, value, entry.type)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {entry.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in entries:
            findings.append(
                EnvFinding("extra", name, f"{name}: key is not documented in the template")
            )
    order = {kind: i for i, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable, f.message))
    return findings
