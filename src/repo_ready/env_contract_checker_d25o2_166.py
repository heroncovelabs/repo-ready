"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; values may be bare or wrapped in single or double
  quotes (double-quoted values honour ``\\"`` and ``\\\\`` escapes).
- An inline comment follows the value: after whitespace for bare values, or
  right after the closing quote for quoted values.  Inside it,
  ``type: int|bool|url|secret`` declares the value type (default ``str``) and
  the word ``optional`` marks the key as not required.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
with the offending line number.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate defines a key the contract does not document;
- ``type``: a value does not match the declared type.

Values of ``secret``-typed keys and of keys with sensitive names (containing
``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY`` ...) are replaced with
:data:`MASK` in every diagnostic, so raw secrets never reach the output.
Diagnostics are sorted by key and then by code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_CODE_ORDER = {"missing": 0, "extra": 1, "type": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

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
    """A single contract violation; ``message`` never holds a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def to_text(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> list[EnvVarSpec]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {number}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {number}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(rest.strip(), number)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {number}: unknown type {value_type!r} for {key}")
        specs.append(
            EnvVarSpec(
                name=key,
                type=value_type,
                required=not _OPTIONAL_RE.search(comment),
                default=value,
                line=number,
            )
        )
    return specs


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None``."""
    if value_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if value_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: list[EnvVarSpec] | str, candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``specs`` (or raw ``.env.example`` text)."""
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be str, got key {key!r}")
        spec = documented.get(key)
        if spec is None:
            shown = _shown(value, is_sensitive_name(key))
            diagnostics.append(
                Diagnostic("extra", key, f"undocumented key (value {shown})")
            )
            continue
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _shown(value, spec.sensitive)
            diagnostics.append(Diagnostic("type", key, f"{reason}, got {shown}"))
    for spec in specs:
        if spec.required and spec.name not in candidate:
            diagnostics.append(
                Diagnostic("missing", spec.name, f"required {spec.type} key is not set")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return ContractReport(tuple(diagnostics))
