"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  The public entry points are:

- :func:`parse_env_example` turns ``.env.example`` text into a tuple of
  :class:`EnvVar` declarations.
- :func:`check_env_contract` compares a candidate mapping (for example
  ``os.environ``) with those declarations and returns a
  :class:`ContractReport`.
- :func:`render_report` formats a report as text.

Template format
---------------
Blank lines and lines starting with ``#`` are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (the quotes are removed); an unquoted value ends at a
`` #`` inline comment.  A key is *required* when its template value is empty
and *optional* otherwise.

An inline comment of the form ``# type: int|bool|url|secret`` declares the
expected type of the variable.  ``secret`` marks the value as secret.  Any
variable whose name looks sensitive (``PASSWORD``, ``SECRET``, ``TOKEN``,
``API_KEY``, ``PRIVATE_KEY``, ``CREDENTIAL``, ...) is also treated as secret.

Masking
-------
Values of secret variables are never written to a diagnostic: they are shown
as :data:`MASK`.  Values of other variables are shown only for ``int`` and
``bool`` types; everything else is masked.  Malformed templates raise
:class:`ValueError`, and diagnostics never include template default values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvVar",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "********"
TYPES = frozenset({"int", "bool", "url", "secret"})

# Lower-cased, alphanumeric-only fragments that mark a variable name as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)
# Value shown in diagnostics for non-secret values of these types.
_SHOWN_TYPES = frozenset({"int", "bool"})

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_COMMENT = re.compile(r"^\s*type:\s*(?P<type>\S+?)\s*$")
_INLINE_COMMENT = re.compile(r"\s#")
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


@dataclass(frozen=True)
class EnvVar:
    """One variable declared in a ``.env.example``.

    ``type`` is one of :data:`TYPES` or ``None`` when unannotated.  ``secret``
    is true for ``# type: secret`` and for sensitive-looking names.
    ``required`` is true when the template value is empty.  ``default`` is the
    template value and must never be shown in diagnostics.
    """

    name: str
    line: int
    type: str | None
    required: bool
    default: str
    secret: bool


@dataclass(frozen=True)
class ContractFinding:
    """One problem.  ``kind`` is ``missing``, ``extra`` or ``type``.

    ``shown`` is the masked value for type problems, or ``None`` when no value
    is shown (extra variables never show their values).
    """

    kind: str
    name: str
    message: str
    shown: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Findings sorted by name then kind; ``ok`` is true when there are none."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return true when a variable name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, type_: str | None, value: str) -> str:
    """Return the text that may be shown for ``value`` of variable ``name``."""
    if type_ in _SHOWN_TYPES and not is_sensitive_name(name):
        return value
    return MASK


def _split_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, inline comment or None)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if not rest:
            return value, None
        if not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    parts = _INLINE_COMMENT.split(raw, maxsplit=1)
    value = parts[0].strip()
    comment = parts[1] if len(parts) == 2 else None
    if comment is None and raw.startswith("#"):
        # A value that is only a comment, e.g. "KEY= # type: int".
        return "", raw[1:]
    return value, comment


def parse_env_example(text: str) -> tuple[EnvVar, ...]:
    """Parse ``.env.example`` text into variable declarations, in file order.

    Raises :class:`ValueError` for malformed lines, unknown type annotations
    and duplicate keys.
    """
    variables: list[EnvVar] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        name, sep, raw = stripped.partition("=")
        name = name.strip()
        if not sep or not _NAME.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(raw, lineno)
        type_: str | None = None
        if comment is not None:
            match = _TYPE_COMMENT.match(comment)
            if match:
                type_ = match.group("type")
                if type_ not in TYPES:
                    raise ValueError(f"line {lineno}: unknown type {type_!r}")
        secret = type_ == "secret" or is_sensitive_name(name)
        variables.append(
            EnvVar(
                name=name,
                line=lineno,
                type=type_,
                required=value == "",
                default=value,
                secret=secret,
            )
        )
    return tuple(variables)


def _type_problem(type_: str, value: str) -> str | None:
    """Return a description of why ``value`` fails ``type_``, or None if it passes."""
    if type_ == "int":
        return None if _INT.fullmatch(value) else "expected an integer"
    if type_ == "bool":
        return None if value.lower() in _BOOL_WORDS else "expected a boolean"
    if type_ == "url":
        try:
            parts = urlsplit(value)
            parts.port  # noqa: B018 - raises ValueError for a bad port
        except ValueError:
            return "expected a URL"
        if not (_URL_SCHEME.fullmatch(parts.scheme or "") and parts.netloc):
            return "expected a URL"
        return None
    if type_ == "secret":
        return "expected a non-empty secret" if value == "" else None
    return None


def check_env_contract(template: tuple[EnvVar, ...] | list[EnvVar], candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the declared ``template`` variables.

    - ``missing``: a required variable is absent or empty in ``candidate``;
    - ``extra``: ``candidate`` sets a name the template does not document;
    - ``type``: a set value does not match the declared type.

    Empty optional variables are accepted without a type check.  Diagnostics
    contain masked values only.
    """
    declared = {var.name: var for var in template}
    findings: list[ContractFinding] = []
    for name, value in candidate.items():
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
    for var in template:
        value = candidate.get(var.name)
        if value is None or value == "":
            if var.required:
                findings.append(ContractFinding("missing", var.name, "required variable is not set"))
            continue
        if var.type is None:
            continue
        problem = _type_problem(var.type, value)
        if problem is not None:
            findings.append(
                ContractFinding("type", var.name, f"{problem} (declared type {var.type})", mask_value(var.name, var.type, value))
            )
    for name in candidate:
        if name not in declared:
            findings.append(ContractFinding("extra", name, "variable is not documented in the template"))
    findings.sort(key=lambda f: (f.name, f.kind))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text, one finding per line.  Never includes secret values."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for f in report.findings:
        suffix = f" [value: {f.shown}]" if f.shown is not None else ""
        lines.append(f"{f.kind}: {f.name}: {f.message}{suffix}")
    return "\n".join(lines)
