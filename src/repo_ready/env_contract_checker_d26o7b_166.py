"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and fully deterministic.

- :func:`parse_env_example` reads ``.env.example`` text into
  :class:`EnvVarSpec` records.  Supported syntax: blank lines, ``#`` comment
  lines, an optional ``export`` prefix, unquoted, single-quoted and
  double-quoted values, inline ``# comments``, and inline type annotations
  ``# type: int|bool|url|secret`` (unannotated keys are ``string``).
- :func:`check_env_contract` compares a candidate mapping (for example
  ``os.environ``) with the parsed spec and reports missing required keys,
  extra undocumented keys and type mismatches as :class:`ContractFinding`
  records, sorted by key and kind.
- :func:`render_report` formats a :class:`ContractReport` as text.

Secret masking
--------------
A key is *sensitive* when its type is ``secret`` or its name contains a
credential-like fragment (``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY``,
...).  Values of sensitive keys are never printed: :func:`mask_value` returns
:data:`MASK`.  An ordinary value that contains a sensitive value as a substring is masked
too, so a secret cannot leak through a non-sensitive key.

Contract rules
--------------
- A template key with an empty value is *required*; a non-empty template value
  is an optional default.
- A candidate value that is absent, ``None`` or the empty string counts as
  unset: it is a ``missing`` finding for required keys and ignored otherwise.
- Only set values are type-checked.  ``int`` accepts an optional sign and
  digits; ``bool`` accepts ``true/false/1/0/yes/no/on/off`` (any case); ``url``
  requires ``scheme://`` followed by non-space characters; ``secret`` and
  ``string`` accept any non-empty text.
- Candidate ``bool`` values are rendered as ``true``/``false`` and other
  non-string values with ``str()`` before checking.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "****"
TYPES = frozenset({"string", "int", "bool", "url", "secret"})

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://\S+$")

# Compacted (lower-cased, alphanumeric-only) name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "signingkey",
    "token",
)


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example``.  Messages cite line numbers, never values."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable: its declared ``type``, whether it is ``required``, and its template ``default``."""

    name: str
    type: str
    required: bool
    default: str
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.  ``kind`` is ``missing``, ``extra`` or ``type``.

    ``message`` never contains a raw sensitive value.
    """

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[ContractFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive(name: str, spec_type: str = "string") -> bool:
    """Return True when a key's value must be masked: ``secret`` type or a credential-like name."""
    if spec_type == "secret":
        return True
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str, spec_type: str = "string", secrets: tuple[str, ...] = ()) -> str:
    """Return ``value`` for ordinary keys and :data:`MASK` for sensitive ones.

    An ordinary value containing any of ``secrets`` as a substring is masked too.
    """
    if is_sensitive(name, spec_type) or any(secret in value for secret in secrets):
        return MASK
    return value


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the right-hand side of ``KEY=`` into (value, trailing comment or '')."""
    stripped = raw.strip()
    if stripped[:1] in ('"', "'"):
        quote = stripped[0]
        i = 1
        chars: list[str] = []
        while i < len(stripped):
            ch = stripped[i]
            if quote == '"' and ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] in '"\\':
                chars.append(stripped[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        rest = stripped[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest
    match = re.search(r"(?:^|\s)#", stripped)
    if match is None:
        return stripped, ""
    return stripped[: match.start()].strip(), stripped[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into ``{name: EnvVarSpec}``.

    Raises :class:`EnvExampleError` on malformed lines, unknown ``# type:``
    annotations, invalid or duplicate names.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        body = line.strip()
        if not body or body.startswith("#"):
            continue
        match = _LINE_RE.match(body)
        if match is None:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        name, raw = match.group(1), match.group(2)
        if name in specs:
            raise EnvExampleError(f"line {lineno}: duplicate key {name} (first defined on line {specs[name].line})")
        value, comment = _parse_value(raw, lineno)
        spec_type = "string"
        if comment:
            annotation = _TYPE_ANNOTATION_RE.search(comment)
            if annotation is not None:
                spec_type = annotation.group(1).lower()
                if spec_type not in TYPES:
                    raise EnvExampleError(f"line {lineno}: unknown type annotation")
        specs[name] = EnvVarSpec(
            name=name,
            type=spec_type,
            required=value == "",
            default=value,
            line=lineno,
        )
    return specs


def _as_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else str(value)


def _type_ok(spec_type: str, value: str) -> bool:
    if spec_type == "int":
        return _INT_RE.match(value) is not None
    if spec_type == "bool":
        return value.lower() in _BOOL_VALUES
    if spec_type == "url":
        return _URL_RE.match(value) is not None
    return True


def check_env_contract(template: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, object]) -> ContractReport:
    """Compare ``candidate`` with a contract.

    ``template`` is either ``.env.example`` text or the mapping returned by
    :func:`parse_env_example`.  The result is deterministic: findings are sorted
    by key, then kind.
    """
    specs = parse_env_example(template) if isinstance(template, str) else dict(template)
    values = {str(k): _as_text(v) for k, v in candidate.items()}

    spec_types = {name: spec.type for name, spec in specs.items()}
    secrets = tuple(
        sorted({v for n, v in values.items() if v and is_sensitive(n, spec_types.get(n, "string"))})
    )

    findings: list[ContractFinding] = []
    for name in sorted(specs):
        spec = specs[name]
        value = values.get(name)
        if value is None or value == "":
            if spec.required:
                findings.append(ContractFinding("missing", name, f"required key {name} is missing or empty"))
            continue
        if not _type_ok(spec.type, value):
            shown = mask_value(name, value, spec.type, secrets)
            findings.append(ContractFinding("type", name, f"{name}: expected {spec.type}, got {shown!r}"))

    for name in sorted(set(values) - set(specs)):
        findings.append(ContractFinding("extra", name, f"undocumented key {name} is not in the contract"))

    findings.sort(key=lambda f: (f.key, f.kind))
    return ContractReport(findings=tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text, one finding per line; ``OK`` when there are no findings."""
    if report.ok:
        return "OK: environment matches the contract"
    lines = [f"{len(report.findings)} problem(s) found:"]
    for finding in report.findings:
        lines.append(f"  [{finding.kind}] {finding.message}")
    return "\n".join(lines)
