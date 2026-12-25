"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from the
process environment.  :func:`parse_env_example` turns template text into
:class:`EnvSpec` records and :func:`check_env_contract` compares a candidate
mapping with them.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``; anything else raises
:class:`EnvExampleParseError`.  Values may be single or double quoted (``\\"``
and ``\\\\`` are escapes inside double quotes) and a ``#`` inside quotes is part
of the value.  An unquoted value ends at a whitespace-preceded ``#``.  A comment
on the same line may annotate the type as ``# type: int|bool|url|secret``; other
comments, including unknown type names, are ignored and the variable is then an
untyped string.  When a key is repeated the first definition supplies the value
and type, and a ``secret`` annotation on any definition applies.

Findings
--------
Every documented key is required.  Findings are ``missing_key``, ``extra_key``
and ``type_mismatch``, sorted in that order and then by variable name.  An
empty string is present, but is not a valid ``int``, ``bool`` or ``url``.

Masking
-------
Only type mismatches quote a value.  It is replaced by :data:`MASK` when the
variable is annotated ``secret`` or has a sensitive name, when it contains the
value of any such variable (from the template or the candidate), or when it
contains ``@`` and so may embed URL credentials.  Parse and type errors never
quote input values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleParseError",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Fixed placeholder, so that not even the length of a value is shown.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"(.*)')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'(.*)")
_ESCAPE_RE = re.compile(r'\\(["\\])')
_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*(int|bool|url|secret)(?![\w|-])", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY"
    r"|(?<![A-Z])(?:KEY|PASS|PWD|AUTH|DSN|SALT|COOKIE)(?![A-Z])",
    re.IGNORECASE,
)


class EnvExampleParseError(ValueError):
    """A ``.env.example`` line cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable.

    ``type`` is one of :data:`TYPES` or ``None`` for an untyped string.  The
    example values are left out of ``repr`` so that they are never echoed.
    """

    name: str
    type: str | None
    line: int
    value: str = field(default="", repr=False)
    shadowed: tuple[str, ...] = field(default=(), repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation; ``value`` is already masked where required.

    ``value`` is ``None`` unless ``kind`` is :data:`TYPE_MISMATCH`.
    """

    kind: str
    variable: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding."""
        if self.ok:
            return "ok: environment matches the contract"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether a variable name suggests that its value is a secret."""
    return _SENSITIVE_RE.search(name) is not None


def _parse_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = raw.strip()
    if stripped[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if stripped[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.fullmatch(stripped)
        if match is None:
            raise EnvExampleParseError(number, "unterminated quoted value")
        value, rest = match.group(1), match.group(2).strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleParseError(number, "unexpected text after quoted value")
        if stripped[0] == '"':
            value = _ESCAPE_RE.sub(r"\1", value)
        return value, rest
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return stripped, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleParseError: When a line is not a valid assignment.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise EnvExampleParseError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _parse_value(match.group(2), number)
        annotation = _ANNOTATION_RE.search(comment)
        var_type = annotation.group(1).lower() if annotation else None
        first = specs.get(name)
        if first is None:
            specs[name] = EnvSpec(name, var_type, number, value)
        else:
            specs[name] = EnvSpec(
                name,
                "secret" if var_type == "secret" else first.type,
                first.line,
                first.value,
                (*first.shadowed, value),
            )
    return specs


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            parts.port  # raises ValueError for a non-numeric or out-of-range port
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def _secret_values(specs: Mapping[str, EnvSpec], environment: Mapping[str, str]) -> set[str]:
    """Collect every non-empty value that must never be shown."""
    secrets: set[str] = set()
    for spec in specs.values():
        if spec.sensitive:
            secrets.update((spec.value, *spec.shadowed))
    for name, value in environment.items():
        spec = specs.get(name)
        if is_sensitive_name(name) or (spec is not None and spec.sensitive):
            secrets.add(value)
    secrets.discard("")
    return secrets


def check_env_contract(example_text: str, environment: Mapping[str, str]) -> EnvContractReport:
    """Validate ``environment`` against the ``.env.example`` text.

    Args:
        example_text: Content of the ``.env.example`` file.
        environment: Candidate variable names mapped to string values.

    Raises:
        TypeError: When ``example_text`` is not a string, ``environment`` is not
            a mapping, or one of its keys or values is not a string.
        EnvExampleParseError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    if not isinstance(environment, Mapping):
        raise TypeError(f"environment must be a mapping, got {type(environment).__name__}")
    for name, value in environment.items():
        # A wrongly typed key or value may itself be a secret: report types only.
        if not isinstance(name, str):
            raise TypeError(f"environment keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environment values must be strings, got {type(value).__name__}")

    secrets = _secret_values(specs, environment)
    findings = [
        EnvContractFinding(MISSING_KEY, name, f"required variable {name!r} is missing")
        for name in specs
        if name not in environment
    ]
    findings.extend(
        EnvContractFinding(EXTRA_KEY, name, f"variable {name!r} is not documented in .env.example")
        for name in environment
        if name not in specs
    )
    for name, spec in specs.items():
        if name not in environment or _matches_type(environment[name], spec.type):
            continue
        value = environment[name]
        if spec.sensitive or "@" in value or any(secret in value for secret in secrets):
            value = MASK
        findings.append(
            EnvContractFinding(
                TYPE_MISMATCH,
                name,
                f"variable {name!r} is not a valid {spec.type}: got {value!r}",
                value,
            )
        )
    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.variable))
    return EnvContractReport(tuple(findings))
