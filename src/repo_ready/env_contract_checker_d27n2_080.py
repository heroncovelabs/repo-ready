"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be double
quoted (``\\"``, ``\\\\`` and ``\\n`` escapes) or single quoted (literal); an
unquoted value ends at a whitespace-preceded ``#``.  The inline comment after a
value may carry annotations:

- ``type: <name>`` where ``<name>`` is one of :data:`TYPES`, default ``str``.
  ``int`` accepts an optionally signed integer, ``bool`` one of
  ``true/false/1/0/yes/no/on/off`` (any case), ``url`` a URL with a scheme and
  host, ``secret`` any non-blank value and ``str`` anything;
- ``optional``: the key may be absent from the candidate.  Keys are required
  otherwise.

For example ``PORT=8000  # type: int, optional``.  Malformed lines, duplicate
keys and unknown types raise :class:`ValueError`; the message names the line
number but never quotes the line, so template secrets are not echoed.

Diagnostics
-----------
Each :class:`EnvDiagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
concerned, a ``message`` and, for type mismatches, the offending ``value``.
Values of ``secret``-typed keys and of keys with a sensitive name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` everywhere, so raw
secrets never appear in messages, ``repr`` or :meth:`EnvContractReport.render`
output.  Diagnostics are sorted by kind in :data:`KINDS` order, then key.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported annotation types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Placeholder shown instead of a sensitive value.
MASK = "****"

_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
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
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One key documented in ``.env.example``."""

    key: str
    type: str = "str"
    required: bool = True
    example: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A single contract violation; ``value`` is already masked if sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.diagnostics)} problem(s)"]
        lines.extend(f"- [{d.kind}] {d.message}" for d in self.diagnostics)
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """Return whether any ``_``-separated word of ``key`` suggests a secret."""
    return any(word in _SENSITIVE_WORDS for word in key.upper().split("_"))


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest.startswith('"'):
        value, tail = _parse_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, tail = rest[1:end], rest[end + 1 :]
    else:
        match = re.search(r"\s#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.start() + 2 :]
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, tail[1:]


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key = match.group("key")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(match.group("rest"), line_no)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match.group("type").lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key}")
        specs.append(
            EnvVarSpec(
                key=key,
                type=type_name,
                required=_OPTIONAL_RE.search(comment) is None,
                example=value,
                line=line_no,
            )
        )
    return tuple(specs)


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_SCHEME_RE.match(parts.scheme) and parts.netloc)


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.match(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if type_name == "url":
        return _is_url(value.strip())
    if type_name == "secret":
        return bool(value.strip())
    return True


def check_env_contract(
    contract: str | Iterable[EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    allow_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract``.

    ``contract`` is ``.env.example`` text or specs from
    :func:`parse_env_example`.  Keys listed in ``allow_extra`` are not reported
    as undocumented.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {spec.key for spec in specs}
    allowed = documented | set(allow_extra)

    diagnostics: list[EnvDiagnostic] = []
    for spec in specs:
        if spec.key not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, spec.key, f"{spec.key}: required key is missing")
                )
            continue
        value = candidate[spec.key]
        if not _matches_type(spec.type, value):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    spec.key,
                    f"{spec.key}: expected {spec.type}, got {shown}",
                    MASK if spec.sensitive else value,
                )
            )
    for key in candidate:
        if key not in allowed:
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, key, f"{key}: key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (KINDS.index(d.kind), d.key))
    return EnvContractReport(tuple(diagnostics))
