"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvKeySpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a :class:`ContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
  Keys must match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n``
  escapes are decoded) or ``'single quoted'`` (taken literally).  A ``#``
  inside quotes is part of the value; after an unquoted value, a ``#`` preceded
  by whitespace starts an inline comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES`.  Keys without one are typed ``str``.
- Every key is required unless its inline comment contains the word
  ``optional`` (for example ``# type: url, optional``).

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number and key, never the value.

Diagnostics
-----------
The report lists :class:`Diagnostic` items of kind ``missing`` (required key
absent), ``extra`` (key not documented in the contract) and ``type_mismatch``
(value does not match the annotated type), sorted by kind in :data:`KINDS`
order and then by key.  A value is masked as :data:`MASK` in every diagnostic
when its key is annotated ``secret`` or its name looks sensitive (it contains
``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY``,
``CREDENTIAL`` and similar markers), so raw secret values never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvKeySpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations; unannotated keys are typed ``str``.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Replacement shown for every secret or sensitive value.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SESSION|COOKIE|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key of a ``.env.example`` file.

    ``type`` is one of :data:`TYPES` or ``"str"``; ``line`` is 1-based.
    """

    name: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def by_kind(self, kind: str) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.kind == kind)

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_NAME.search(name))


def _parse_double_quoted(body: str, line_no: int, key: str) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            escaped = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double quote for {key}")


def _split_value(raw: str, line_no: int, key: str) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] == '"':
        value, rest = _parse_double_quoted(raw[1:], line_no, key)
    elif raw[:1] == "'":
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single quote for {key}")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw, ""
        return raw[: match.start()].rstrip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value for {key}")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvKeySpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: For a malformed line, duplicate key, unterminated quote or
            unknown ``# type:`` annotation.  Messages never include values.
    """
    specs: dict[str, EnvKeySpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key} (first on line {specs[key].line})")
        value, comment = _split_value(raw_value, line_no, key)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if type_match and value_type not in TYPES:
            raise ValueError(
                f"line {line_no}: unknown type {type_match.group(1)!r} for {key}; expected one of {', '.join(TYPES)}"
            )
        specs[key] = EnvKeySpec(
            name=key,
            default=value,
            type=value_type,
            required=not _OPTIONAL.search(comment),
            line=line_no,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvKeySpec] | str,
    candidate: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> ContractReport:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: Specs from :func:`parse_env_example`, or raw
            ``.env.example`` text to parse.
        candidate: The runtime mapping to check, such as ``os.environ``.
        allow_extra: When true, undocumented keys are not reported.

    Raises:
        TypeError: When a candidate key or value is not a string.  The
            message names the key and type, never the value.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[Diagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate entries must be strings, got {type(value).__name__} for {key!r}")
        spec = specs.get(key)
        if spec is None:
            if not allow_extra:
                shown = _shown(value, is_sensitive_name(key))
                diagnostics.append(
                    Diagnostic(EXTRA, key, f"{key} is not documented in .env.example (value {shown})", shown)
                )
            continue
        if not _matches_type(value, spec.type):
            shown = _shown(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    key,
                    f"{key} expects type {spec.type} (line {spec.line}), got {shown}",
                    shown,
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            diagnostics.append(
                Diagnostic(MISSING, key, f"{key} is required by .env.example line {spec.line} but missing")
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return ContractReport(tuple(diagnostics))
