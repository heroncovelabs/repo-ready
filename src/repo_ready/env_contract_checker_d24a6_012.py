"""Check a runtime environment against the contract in a ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a ``#`` that starts the value or
follows whitespace.  The trailing comment may carry a type annotation
``# type: <type>`` where ``<type>`` is one of :data:`TYPES` (``string`` when
absent).  A key whose
example value is empty is required; a key with a non-empty example value is
optional, the value being its documented default.  Malformed lines, unknown
types and duplicate keys raise :class:`EnvExampleError`.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Sensitive values are replaced by
:data:`MASK` in every finding and rendered message, and spec defaults are
excluded from ``repr`` so raw values never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Supported type annotations.
TYPES = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
KINDS = ("missing", "extra", "type")

#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "********"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|AUTH|PRIVATE|API_?KEY|ACCESS_?KEY",
    re.IGNORECASE,
)


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable."""

    name: str
    type: str
    required: bool
    line: int
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[ContractFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"[{f.kind}] {f.message}" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` for display, replaced by :data:`MASK` if sensitive."""
    return MASK if sensitive else value


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvExampleError(line, "unterminated quoted value")
        value, rest = raw[1:end], raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        return value, rest[1:].strip()
    if raw.startswith("#"):
        return "", raw[1:].strip()
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise EnvExampleError(number, "expected KEY=VALUE")
        if not _KEY_RE.match(key):
            raise EnvExampleError(number, f"invalid key {key!r}")
        if key in seen:
            raise EnvExampleError(number, f"duplicate key {key}")
        value, comment = _split_value(raw, number)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "string"
        if var_type not in TYPES:
            raise EnvExampleError(number, f"unknown type {var_type!r} for {key}")
        seen.add(key)
        specs.append(EnvVarSpec(key, var_type, not value, number, value))
    return tuple(specs)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: tuple[EnvVarSpec, ...] | list[EnvVarSpec] | str,
    env: Mapping[str, str],
) -> ContractReport:
    """Validate ``env`` against ``specs`` (or raw ``.env.example`` text).

    Reports required keys absent from ``env``, keys in ``env`` the template
    does not document, and values not matching their declared type.  Findings
    are sorted by kind in :data:`KINDS` order, then key.
    """
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    documented = {spec.name: spec for spec in specs}
    findings: list[ContractFinding] = []
    for name, spec in documented.items():
        if name not in env:
            if spec.required:
                findings.append(
                    ContractFinding("missing", name, f"{name}: required key is not set")
                )
            continue
        if not _matches_type(env[name], spec.type):
            shown = mask_value(env[name], spec.sensitive)
            findings.append(
                ContractFinding(
                    "type",
                    name,
                    f"{name}: expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for name in env:
        if name not in documented:
            shown = mask_value(env[name], is_sensitive_name(name))
            findings.append(
                ContractFinding(
                    "extra",
                    name,
                    f"{name}: undocumented key (value {shown!r})",
                    shown,
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.key))
    return ContractReport(tuple(findings))
