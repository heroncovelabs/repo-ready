"""Check a runtime environment against the contract documented in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns
``.env.example`` text into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be double-quoted (``\\`` escapes the next character, ``\\n`` is a
  newline), single-quoted (literal) or bare.  A ``#`` inside quotes is part of
  the value; outside quotes, ``#`` at the start of the value or after
  whitespace starts an inline comment.
- An inline comment may carry ``type: <name>`` with one of :data:`TYPES`
  (``str`` when absent) and the word ``optional``; every other key is required,
  e.g. ``PORT=8080  # type: int`` or ``DEBUG=false # type: bool, optional``.

Malformed lines, invalid key names, unknown types and duplicate keys raise
:class:`ValueError` naming the line number only, never its content.

Diagnostics
-----------
Diagnostics are sorted by kind (:data:`KINDS` order) then key.  A value only
ever appears in a ``type_mismatch`` message, and the value of a key annotated
``secret`` or with a sensitive name (see :func:`is_sensitive_name`) is replaced
by :data:`MASK`.  Missing and extra keys are reported by name only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "Diagnostic",
    "EnvContractReport",
    "EnvVarSpec",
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

#: Supported value types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for masked values; it never depends on the raw value.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*(\w+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key; ``default`` is excluded from ``repr`` to avoid leaks."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        """Return one line per diagnostic, or ``"ok"`` when there are none."""
        if self.ok:
            return "ok"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return _SENSITIVE_NAME.search(name) is not None


def _parse_quoted(rest: str, number: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into the unquoted value and the remainder."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_ESCAPES.get(escaped, escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {number}: unterminated quoted value")


def _split_unquoted(rest: str) -> tuple[str, str]:
    """Split a bare value from its inline comment (``#`` at start or after whitespace)."""
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() - 1 :]


def _parse_line(line: str, number: int) -> EnvVarSpec | None:
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    export = _EXPORT.match(text)
    if export is not None:
        text = text[export.end() :]
    key, sep, rest = text.partition("=")
    key = key.strip()
    if not sep:
        raise ValueError(f"line {number}: expected KEY=VALUE")
    if not _KEY.fullmatch(key):
        raise ValueError(f"line {number}: invalid key name")
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, remainder = _parse_quoted(rest, number)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        comment = remainder
    else:
        value, comment = _split_unquoted(rest)
    type_match = _TYPE_ANNOTATION.search(comment)
    value_type = type_match.group(1).lower() if type_match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {number}: unknown type annotation {value_type!r}")
    return EnvVarSpec(
        name=key,
        type=value_type,
        required=_OPTIONAL.search(comment) is None,
        default=value,
        line=number,
    )


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        spec = _parse_line(line, number)
        if spec is None:
            continue
        if spec.name in specs:
            raise ValueError(f"line {number}: duplicate key {spec.name!r}")
        specs[spec.name] = spec
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    report_extra: bool = True,
) -> EnvContractReport:
    """Validate ``env`` against ``specs`` from :func:`parse_env_example`.

    Reports required keys absent from ``env``, keys in ``env`` that ``specs``
    does not document (unless ``report_extra`` is false, useful for a full
    ``os.environ``) and values that do not match their annotated type.
    """
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic(MISSING, name, f"required key {name!r} is missing")
                )
            continue
        value = env[name]
        if _matches_type(value, spec.type):
            continue
        shown = MASK if spec.sensitive else repr(value)
        diagnostics.append(
            Diagnostic(
                TYPE_MISMATCH, name, f"key {name!r} expected {spec.type}, got {shown}"
            )
        )
    if report_extra:
        for name in env:
            if name not in specs:
                diagnostics.append(
                    Diagnostic(EXTRA, name, f"key {name!r} is not documented in .env.example")
                )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
