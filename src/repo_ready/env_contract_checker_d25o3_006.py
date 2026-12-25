"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns
``.env.example`` text into :class:`EnvVarSpec` declarations and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning findings sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- A value may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes),
  single-quoted (taken literally) or bare.  ``#`` inside quotes is part of the
  value; in a bare value a ``#`` at the start or after whitespace opens an
  inline comment.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret``, and the word ``optional``, e.g.
  ``PORT=8080  # type: int, optional``.  Keys are required unless marked
  ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number but never the line's value.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (see :data:`SENSITIVE_WORDS`).  Sensitive values are
replaced by :data:`MASK` in every finding message, finding field, report line
and ``repr``; raw candidate values are never stored on findings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_WORDS",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported inline type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; fixed so length never leaks.
MASK = "****"

#: Name fragments that mark a key as sensitive regardless of its annotation.
SENSITIVE_WORDS: tuple[str, ...] = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "CREDENTIAL",
    "PRIVATE",
    "APIKEY",
    "API_KEY",
    "ACCESS_KEY",
    "AUTH",
    "DSN",
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One ``.env.example`` declaration.

    ``type`` is one of :data:`TYPES` or ``None`` for an unannotated string.
    ``example`` is the documented example value and is left out of ``repr``.
    """

    name: str
    type: str | None = None
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One result of :func:`check_env_contract`.

    ``shown_value`` is the offending value as safe to display: :data:`MASK`
    for sensitive keys, ``""`` when the finding is not about a value.
    """

    kind: str
    key: str
    message: str
    expected_type: str | None = None
    shown_value: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive(name: str) -> bool:
    """Whether ``name`` contains a word from :data:`SENSITIVE_WORDS`."""
    upper = name.upper()
    return any(word in upper for word in SENSITIVE_WORDS)


def _split_value(rest: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in _ESCAPES:
                chars.append(_ESCAPES[rest[index + 1]])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into declarations keyed by name, in file order.

    Raises:
        ValueError: For a line that is not ``KEY=VALUE``, an invalid key, an
            unterminated or trailing-text quoted value, an unknown type
            annotation or a duplicate key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        key = match.group("key")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest"), line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL.search(comment) is None,
            example=value,
        )
    return specs


def _valid(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against an ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        env: The candidate runtime mapping of names to string values.

    Returns:
        Findings sorted by kind (:data:`KINDS` order) then key: required keys
        absent from ``env``, keys in ``env`` the contract does not document,
        and documented values that do not match their annotated type.

    Raises:
        TypeError: When an ``env`` key or value is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    specs = parse_env_example(example) if isinstance(example, str) else example
    findings: list[EnvFinding] = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"env keys and values must be strings (key {key!r})")
        spec = specs.get(key)
        if spec is None:
            findings.append(
                EnvFinding(EXTRA_KEY, key, f"{key} is set but not documented in .env.example")
            )
        elif not _valid(value, spec.type):
            shown = _shown(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"{key} value {shown} is not a valid {spec.type}",
                    expected_type=spec.type,
                    shown_value=shown,
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in env:
            findings.append(
                EnvFinding(MISSING_KEY, key, f"{key} is required by .env.example but not set")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each (``"OK"`` when empty)."""
    if not findings:
        return "OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
