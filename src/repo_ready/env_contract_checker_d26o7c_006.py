"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t``).  A
  ``#`` inside quotes is part of the value; after an unquoted value a ``#``
  preceded by whitespace starts an inline comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES`.  A trailing ``?`` (``# type: url?``) marks the
  key optional.  Unannotated keys have type ``str`` and are required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`;
the message names the line number but never the value.

Diagnostics
-----------
Issues are ``missing_key`` (a required key is absent), ``extra_key`` (the
candidate holds a key the example does not document) and ``type_mismatch`` (a
value does not parse as its declared type).  An empty value for an optional key
counts as unset.  Issues are sorted by kind in :data:`KINDS` order, then key.

Every value whose key is annotated ``secret`` or has a sensitive name (see
:func:`is_sensitive_name`) is replaced by :data:`MASK` in issues, messages and
formatted output, so raw secret values never appear in diagnostics.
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
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractIssue",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Issue kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; fixed so it leaks no length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype:\s*([A-Za-z]+)(\?)?")
_INTEGER = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|SIGNATURE|DSN"
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` so specs can
    be logged without exposing it.
    """

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractIssue:
    """One diagnostic; ``value`` is the masked display value or ``None``."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    """The sorted issues found by :func:`check_env_contract`."""

    issues: tuple[EnvContractIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def format(self) -> str:
        """Return one ``kind key: message`` line per issue, or ``ok``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{issue.kind} {issue.key}: {issue.message}" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "issues": [issue.to_dict() for issue in self.issues]}


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return _SENSITIVE_NAME.search(name.upper()) is not None


def _parse_double_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw.startswith('"'):
        value, remainder = _parse_double_quoted(raw[1:], lineno)
    elif raw.startswith("'"):
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, remainder = raw[1:end], raw[end + 1 :]
    else:
        match = re.search(r"(^|\s)#", raw)
        if match is None:
            return raw, ""
        return raw[: match.start()].rstrip(), raw[match.end() :]
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, remainder[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line that is not ``KEY=value``, an invalid key, a
            duplicate key, an unterminated quote or an unknown type annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        export = _EXPORT.match(stripped)
        if export is not None:
            stripped = stripped[export.end() :]
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, lineno)
        type_name, required = "str", True
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            type_name = annotation.group(1).lower()
            required = annotation.group(2) is None
            if type_name not in TYPES:
                raise ValueError(
                    f"line {lineno}: unknown type {annotation.group(1)!r} for {key!r}; "
                    f"expected one of {', '.join(TYPES)}"
                )
        specs[key] = EnvVarSpec(key, type_name, required, value, lineno)
    return specs


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INTEGER.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOLEANS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping to check, such as ``os.environ``.

    Returns:
        An :class:`EnvContractReport` whose issues are sorted by kind, then key,
        with sensitive values masked.

    Raises:
        ValueError: When ``example`` text is malformed.
        TypeError: When a candidate key or value is not a string.
    """
    specs = parse_env_example(example) if isinstance(example, str) else example
    issues: list[EnvContractIssue] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be strings, got key {key!r}")
        spec = specs.get(key)
        if spec is None:
            shown = _display(value, is_sensitive_name(key))
            issues.append(
                EnvContractIssue(EXTRA_KEY, key, f"undocumented key with value {shown}", shown)
            )
            continue
        if not value and not spec.required:
            continue
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            issues.append(
                EnvContractIssue(TYPE_MISMATCH, key, f"expected {spec.type}, got {shown}", shown)
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            issues.append(
                EnvContractIssue(MISSING_KEY, key, f"required {spec.type} key is not set")
            )
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return EnvContractReport(tuple(issues))
