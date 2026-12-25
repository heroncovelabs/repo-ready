"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text and :func:`check_env_contract` compares a candidate mapping
(for example ``os.environ``) with it, returning findings sorted by kind and
key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).
- An unquoted value ends at a ``#`` preceded by whitespace; a quoted value
  may only be followed by whitespace and a comment.
- An inline comment may annotate the entry: ``# type: int`` (one of
  :data:`TYPES`) and the word ``optional`` marking a key that may be absent.
  Keys without a type annotation are plain strings; keys are required unless
  marked optional.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
with the offending line number.

Masking
-------
Values annotated ``secret`` and values whose key looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every finding.
Extra and missing keys never carry a value, so a raw secret cannot reach the
diagnostics.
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
    "check_env_contract",
    "check_env_example",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Fixed-width replacement so masked output does not leak a value's length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    expected_type: str = ""
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` contains a sensitive token such as ``SECRET`` or ``TOKEN``."""
    tokens = re.split(r"[^A-Z0-9]+", name.upper())
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def _parse_double_quoted(body: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    text = raw.strip()
    if text[:1] in ("'", '"'):
        if text[0] == '"':
            value, rest = _parse_double_quoted(text[1:], lineno)
        else:
            close = text.find("'", 1)
            if close < 0:
                raise ValueError(f"line {lineno}: unterminated single-quoted value")
            value, rest = text[1:close], text[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    if text.startswith("#"):
        return "", text[1:]
    match = re.search(r"\s#", text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in entries:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        default, comment = _parse_value(raw_value, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_name!r} for {name!r}")
        entries[name] = EnvEntry(
            name=name,
            default=default,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=lineno,
        )
    return entries


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``candidate`` with ``contract`` and return sorted findings.

    Findings are sorted by kind (:data:`KINDS` order) then key.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    findings: list[EnvFinding] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    for name, entry in contract.items():
        if name not in candidate:
            if entry.required:
                findings.append(
                    EnvFinding(MISSING, name, f"required key {name!r} is missing", entry.type)
                )
            continue
        value = candidate[name]
        if not _matches_type(value, entry.type):
            shown = MASK if entry.sensitive else value
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects {entry.type}, got {shown!r}",
                    entry.type,
                    shown,
                )
            )
    for name in candidate:
        if name not in contract:
            findings.append(EnvFinding(EXTRA, name, f"key {name!r} is not documented"))
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def check_env_example(text: str, candidate: Mapping[str, str]) -> list[EnvFinding]:
    """Parse ``.env.example`` ``text`` and check ``candidate`` against it."""
    return check_env_contract(parse_env_example(text), candidate)


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as ``kind: message`` lines, or ``ok`` when there are none."""
    if not findings:
        return "ok"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
