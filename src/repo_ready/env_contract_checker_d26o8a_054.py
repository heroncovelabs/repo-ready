"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same findings in the same order.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (``#`` inside quotes is literal; double quotes honour ``\\"`` and
``\\\\`` escapes).  An unquoted value ends at whitespace followed by ``#``.

The trailing comment may carry an annotation::

    PORT=8080            # type: int
    DEBUG=false          # type: bool optional
    API_TOKEN=           # type: secret

``type:`` names one of :data:`TYPES` (default ``string``); a ``secret`` must
be non-empty.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, duplicate keys and unknown types raise
:class:`EnvExampleError`; its message cites the line number only, never the
line text.

Validation and masking
----------------------
:func:`check_env_contract` reports keys missing from the candidate mapping,
candidate keys the template does not document, and values that do not match
their declared type.  Values of ``secret`` keys and of keys whose name looks
sensitive (see :data:`SENSITIVE_NAME`) are rendered as :data:`MASK` in every
message; values of undocumented keys are never rendered at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_NAME",
    "TYPE_MISMATCH",
    "TYPES",
    "ContractReport",
    "EnvExampleError",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
]

#: Supported annotation types.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Replacement shown for any masked value; fixed so length is not leaked.
MASK = "********"

#: Key names matching this pattern are treated as secrets whatever their type.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT = re.compile(r"[+-]?\d+")
_KEY_LINE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)


class EnvExampleError(ValueError):
    """Raised for a ``.env.example`` template that cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` template."""

    name: str
    type: str = "string"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation; ``message`` never holds a raw secret."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`check_env_contract`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Render one ``kind: key: message`` line per finding."""
        return "\n".join(f"{f.kind}: {f.key}: {f.message}" for f in self.findings)


def is_sensitive(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(SENSITIVE_NAME.search(name))


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest.lstrip()[:1] in ("'", '"'):
        rest = rest.lstrip()
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in '"\\':
                chars.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                tail = rest[i + 1 :].strip()
                if tail and not tail.startswith("#"):
                    raise EnvExampleError(f"line {line_no}: unexpected text after quoted value")
                return "".join(chars), tail[1:]
            chars.append(ch)
            i += 1
        raise EnvExampleError(f"line {line_no}: unterminated quoted value")
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs, in template order."""
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_LINE.fullmatch(line)
        if match is None:
            raise EnvExampleError(f"line {line_no}: expected KEY=VALUE")
        name, rest = match.groups()
        if name in seen:
            raise EnvExampleError(f"line {line_no}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "string"
        if type_name not in TYPES:
            raise EnvExampleError(f"line {line_no}: unknown type {type_name!r} for {name}")
        specs.append(
            EnvSpec(
                name=name,
                type=type_name,
                required=_OPTIONAL.search(comment) is None,
                default=value,
                line=line_no,
            )
        )
    return tuple(specs)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    example: str | tuple[EnvSpec, ...], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``.env.example`` text or parsed specs."""
    specs = parse_env_example(example) if isinstance(example, str) else example
    documented = {spec.name: spec for spec in specs}
    findings: list[EnvFinding] = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding(MISSING_KEY, spec.name, "required key is not set")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.secret else repr(value)
            findings.append(
                EnvFinding(TYPE_MISMATCH, spec.name, f"expected {spec.type}, got {shown}")
            )
    for name in candidate:
        if name not in documented:
            findings.append(
                EnvFinding(EXTRA_KEY, name, "key is not documented in .env.example")
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.key))
    return ContractReport(tuple(findings))
