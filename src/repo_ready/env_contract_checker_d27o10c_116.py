"""Deterministic check of a runtime environment against ``.env.example``.

``parse_env_example(text)`` reads a ``.env.example`` file and returns the
documented variables as :class:`EnvVarSpec` objects.  ``check_env_contract``
compares a candidate mapping (for example ``os.environ`` or a loaded env file)
with those specs and reports:

- ``missing_required``: a required key is absent or empty;
- ``extra_undocumented``: a candidate key that ``.env.example`` does not document;
- ``type_mismatch``: a non-empty value that fails its declared type.

Syntax supported by the parser
------------------------------
- ``#`` comment lines and blank lines are ignored.
- ``KEY=value``, ``export KEY=value``; keys match ``[A-Za-z_][A-Za-z0-9_]*``.
- Double- or single-quoted values (double quotes honour ``\\"`` and ``\\\\``);
  text after the closing quote may be an inline comment.
- Unquoted values end at an inline comment, i.e. a ``#`` preceded by
  whitespace.  A ``#`` with no preceding whitespace is part of the value.
- Inline annotations in a comment: ``# type: int|bool|url|secret`` (also the
  aliases ``integer``, ``boolean``, ``string``) and ``# required``.

Required / secret rules
-----------------------
A variable is required when it is annotated ``# required`` or when its
documented value is empty.  A variable is secret when its type is ``secret``
or its name contains a sensitive fragment (``secret``, ``token``,
``password``, ``passwd``, ``apikey``, ``accesskey``, ``privatekey``,
``credential``).  Secret values are never shown: every diagnostic renders
them as :data:`MASK`.  Diagnostics never echo a value except a non-secret
value that failed its type check.

Only the Python standard library is used; results are deterministic and
findings are sorted by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "ContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "Finding",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "render_report",
]

MASK = "***"

TYPES = ("int", "bool", "url", "secret")

# Aliases accepted in ``# type:`` annotations, mapped to canonical type names.
_TYPE_ALIASES = {
    "int": "int",
    "integer": "int",
    "bool": "bool",
    "boolean": "bool",
    "url": "url",
    "uri": "url",
    "secret": "secret",
    "string": None,
    "str": None,
}

_SENSITIVE_FRAGMENTS = (
    "secret",
    "token",
    "password",
    "passwd",
    "apikey",
    "accesskey",
    "privatekey",
    "credential",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_REQUIRED_ANNOTATION_RE = re.compile(r"#\s*required\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*$")


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example``.  Messages never echo values."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in ``.env.example``.

    ``declared_empty`` records whether the documented value was empty; the
    documented value itself is deliberately not stored so it cannot leak.
    """

    name: str
    type: str | None
    required: bool
    secret: bool
    declared_empty: bool
    line: int


@dataclass(frozen=True)
class Finding:
    """One contract violation.  ``shown`` is the masked-safe value, if any."""

    kind: str
    key: str
    message: str
    shown: str | None = None


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    @property
    def missing_required(self) -> tuple[str, ...]:
        return tuple(f.key for f in self.by_kind("missing_required"))

    @property
    def extra_undocumented(self) -> tuple[str, ...]:
        return tuple(f.key for f in self.by_kind("extra_undocumented"))

    @property
    def type_mismatch(self) -> tuple[str, ...]:
        return tuple(f.key for f in self.by_kind("type_mismatch"))


def is_sensitive_name(name: str) -> bool:
    """True when a variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    stripped = raw.lstrip()
    if stripped[:1] in ('"', "'"):
        quote = stripped[0]
        chars: list[str] = []
        i = 1
        while i < len(stripped):
            ch = stripped[i]
            if quote == '"' and ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] in '"\\':
                chars.append(stripped[i + 1])
                i += 2
                continue
            if ch == quote:
                return "".join(chars), stripped[i + 1 :].strip()
            chars.append(ch)
            i += 1
        raise EnvExampleError(f"line {line_no}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", stripped)
    if match is None:
        return stripped.strip(), ""
    value = stripped[: match.start()].strip()
    return value, stripped[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into ``{name: EnvVarSpec}``.

    Raises :class:`EnvExampleError` for malformed lines, duplicate keys,
    unknown ``# type:`` annotations.  Error messages carry line numbers only.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        if "=" not in line:
            raise EnvExampleError(f"line {line_no}: expected KEY=value")
        name, _, rest = line.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvExampleError(f"line {line_no}: invalid variable name")
        if name in specs:
            raise EnvExampleError(f"line {line_no}: duplicate variable {name}")
        value, comment = _split_value(rest, line_no)

        type_match = _TYPE_ANNOTATION_RE.search(comment)
        type_name: str | None = None
        if type_match is not None:
            word = type_match.group(1).lower()
            if word not in _TYPE_ALIASES:
                raise EnvExampleError(f"line {line_no}: unknown type annotation")
            type_name = _TYPE_ALIASES[word]

        declared_empty = value == ""
        required = declared_empty or _REQUIRED_ANNOTATION_RE.search(comment) is not None
        secret = type_name == "secret" or is_sensitive_name(name)
        specs[name] = EnvVarSpec(
            name=name,
            type=type_name,
            required=required,
            secret=secret,
            declared_empty=declared_empty,
            line=line_no,
        )
    return specs


def _type_ok(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.match(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_WORDS
    if type_name == "url":
        parts = urlsplit(value)
        return bool(_SCHEME_RE.match(parts.scheme or "")) and bool(parts.netloc)
    return True  # "secret" and untyped values: presence is the only check


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    candidate: Mapping[str, Any],
) -> ContractReport:
    """Compare ``candidate`` with documented ``specs``.

    A candidate value of ``None`` or ``""`` counts as absent.  Findings are
    sorted by kind then key so output is deterministic.
    """
    findings: list[Finding] = []
    values = {str(k): _as_text(v) for k, v in candidate.items()}

    for name in sorted(specs):
        spec = specs[name]
        value = values.get(name)
        if value is None or value == "":
            if spec.required:
                findings.append(
                    Finding("missing_required", name, f"{name}: required variable is missing or empty")
                )
            continue
        if spec.type is None or _type_ok(spec.type, value):
            continue
        if spec.secret:
            shown = MASK
            message = f"{name}: value is not a valid {spec.type}"
        else:
            shown = value
            message = f"{name}: expected {spec.type}, got {value!r}"
        findings.append(Finding("type_mismatch", name, message, shown))

    for name in sorted(values):
        if name in specs:
            continue
        findings.append(Finding("extra_undocumented", name, f"{name}: not documented in .env.example"))

    order = {"missing_required": 0, "extra_undocumented": 1, "type_mismatch": 2}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text.  Secret values are masked; see module docs."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for finding in report.findings:
        lines.append(f"  [{finding.kind}] {finding.message}")
    return "\n".join(lines)
