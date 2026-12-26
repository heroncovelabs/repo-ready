"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same findings and the same rendered report.

:func:`parse_env_example` reads the text of a ``.env.example`` file into a
tuple of :class:`EnvVar` declarations.  :func:`validate_env_contract` compares
a candidate mapping (for example ``os.environ``) with those declarations and
returns an :class:`EnvContractResult`.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- Lines read ``KEY=VALUE`` with an optional ``export`` prefix.
- Values may be single or double quoted (no escape processing).  An unquoted
  value ends at a whitespace-preceded ``#``.
- A trailing comment may carry an inline type annotation
  ``# type: int|bool|url|secret``.  Without one the type is ``string``.
  ``secret`` is also implied for names that look sensitive (``PASSWORD``,
  ``API_KEY``, ``TOKEN``, ...).
- A key with an empty template value is required; a key with a non-empty
  template value is optional and falls back to that value.
- The first definition of a key wins.
- Malformed lines raise :class:`EnvExampleError` naming only the line number,
  never the line content, so a pasted secret is not echoed.

Checks
------
- ``missing_required`` (error): a required key is absent or empty.
- ``extra_undocumented`` (warning): a candidate key is not in the template.
- ``type_mismatch`` (error): a non-empty value does not fit its declared type.
  ``int`` is an optional sign and digits; ``bool`` is one of
  ``true/false/1/0/yes/no/on/off`` (case-insensitive); ``url`` needs a scheme
  and a host; ``string`` and ``secret`` accept any non-empty value.

Masking
-------
Values of secret and sensitive variables are never rendered: they appear as
:data:`MASK`.  Every rendered message is also scrubbed of the raw text of all
secret values, so a secret cannot leak through another message.  Values of
other variables are shown with ``repr`` in type-mismatch messages only.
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
    "EnvContractError",
    "EnvContractFinding",
    "EnvContractResult",
    "EnvExampleError",
    "EnvVar",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
    "validate_env_contract",
]

MASK = "***"
TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing_required", "extra_undocumented", "type_mismatch")

_SEVERITY = {"missing_required": "error", "extra_undocumented": "warning", "type_mismatch": "error"}
_ASSIGNMENT = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=(?P<rest>.*)$")
_INLINE_COMMENT = re.compile(r"\s#")
_TYPE_ANNOTATION = re.compile(r"(?:^|\s)type:\s*(?P<type>\S*)", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*")

# Fragments of a compacted (lower-cased, alphanumeric-only) name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")


class EnvContractError(ValueError):
    """Base class for contract checker errors."""


class EnvExampleError(EnvContractError):
    """A ``.env.example`` line could not be parsed.  The message names the line number only."""


@dataclass(frozen=True)
class EnvVar:
    """One declared variable.  ``default`` is the template value (``""`` when empty)."""

    name: str
    type: str
    default: str
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvContractFinding:
    """One problem.  ``severity`` is ``"error"`` or ``"warning"``."""

    kind: str
    severity: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractResult:
    """Findings sorted by kind (in :data:`KINDS` order), then variable, then message."""

    findings: tuple[EnvContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no error-severity findings."""
        return not any(f.severity == "error" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """True when the variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: str) -> str:
    """Return the placeholder that stands in for a masked value."""
    return MASK


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-text-after-#)."""
    stripped = rest.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {line_no}: unterminated quoted value")
        value = stripped[1:end]
        tail = stripped[end + 1 :].strip()
        if not tail:
            return value, ""
        if not tail.startswith("#"):
            raise EnvExampleError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:]
    if stripped.startswith("#"):
        return "", stripped[1:]
    match = _INLINE_COMMENT.search(stripped)
    if match is None:
        return stripped, ""
    return stripped[: match.start()].strip(), stripped[match.end() :]


def parse_env_example(text: str) -> tuple[EnvVar, ...]:
    """Parse ``.env.example`` text into declarations, in template order."""
    seen: dict[str, EnvVar] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise EnvExampleError(f"line {line_no}: not a KEY=VALUE assignment")
        name = match.group("name")
        value, comment = _split_value(match.group("rest"), line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        declared = annotation.group("type").lower() if annotation else ""
        if annotation and declared not in TYPES:
            raise EnvExampleError(f"line {line_no}: unknown type annotation")
        if name in seen:
            continue
        secret = declared == "secret" or (not declared and is_sensitive_name(name))
        if secret:
            kind = "secret"
        else:
            kind = declared or "string"
        seen[name] = EnvVar(
            name=name,
            type=kind,
            default=value,
            required=value == "",
            secret=secret or is_sensitive_name(name),
            line=line_no,
        )
    return tuple(seen.values())


def _fits(kind: str, value: str) -> bool:
    if kind == "int":
        return _INT.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOL_WORDS
    if kind == "url":
        if any(ch.isspace() for ch in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return _SCHEME.fullmatch(parts.scheme) is not None and bool(parts.netloc)
    return True  # string and secret accept any non-empty value


def _scrub(text: str, secrets: frozenset[str]) -> str:
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, MASK)
    return text


def validate_env_contract(
    declarations: tuple[EnvVar, ...] | list[EnvVar],
    candidate: Mapping[str, str],
) -> EnvContractResult:
    """Compare a candidate mapping with declared variables and return the findings."""
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    declared = {var.name: var for var in declarations}
    secret_values = frozenset(
        value for var in declarations if var.secret for value in (var.default, candidate.get(var.name, "")) if value
    )
    findings: list[EnvContractFinding] = []

    def add(kind: str, variable: str, message: str) -> None:
        findings.append(
            EnvContractFinding(kind, _SEVERITY[kind], variable, _scrub(message, secret_values))
        )

    for var in declarations:
        value = candidate.get(var.name, "")
        if value == "":
            if var.required:
                add("missing_required", var.name, f"required variable {var.name} is missing")
            continue
        if var.secret:
            shown = MASK
        else:
            shown = repr(value)
        if not _fits(var.type, value):
            add("type_mismatch", var.name, f"{var.name} expects {var.type}, got {shown}")

    for name in candidate:
        if name not in declared:
            add("extra_undocumented", name, f"variable {name} is not documented in .env.example")

    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable, f.message))
    return EnvContractResult(tuple(findings))


def render_report(result: EnvContractResult) -> str:
    """Render findings one per line as ``severity kind: message``; ``OK`` when empty."""
    if not result.findings:
        return "OK: environment matches .env.example"
    return "\n".join(f"{f.severity} {f.kind}: {f.message}" for f in result.findings)
