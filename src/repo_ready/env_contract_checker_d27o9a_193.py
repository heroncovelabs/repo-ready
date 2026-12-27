"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvKeySpec` records and :func:`check_env_contract` compares a candidate
mapping (for example ``os.environ``) with them.  Nothing is read from disk or
from the process environment, and results never depend on mapping order.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.

- An unquoted value ends at a ``#`` that starts it or follows whitespace.
- A single-quoted value is literal; a double-quoted value understands the
  escapes ``\\n``, ``\\r``, ``\\t``, ``\\\\``, ``\\"`` and ``\\$``.  Quoted values
  may contain ``#`` and may span lines.
- The inline comment may carry ``type: int|bool|url|secret`` (any case), after
  or before other prose.  Keys without an annotation accept any value.
- Every documented key is required unless its inline comment also carries the
  marker ``optional``, as in ``# optional`` or ``# type: int, optional``.

The first definition of a key wins, but a key is secret if any definition says
so.

Validation
----------
Candidate values are strings; numbers and booleans are converted to text and
``None`` means unset.  An empty value fails every annotated type, except on an
optional key where it counts as unset.

Findings are sorted by kind in :data:`KINDS` order, then variable and line.

Masking
-------
Only type mismatches display a value.  It is replaced by :data:`MASK` when the
key is annotated ``secret`` or has a sensitive name, when the value looks like
it embeds credentials, or when it contains the value of any sensitive key.
Malformed lines, unknown annotations and undocumented values are never quoted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExample",
    "EnvKeySpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Type of a key without a (known) annotation.
UNTYPED = "string"

#: Replacement for values that must not be displayed.
MASK = "***"

#: Finding kinds, in report order.
MALFORMED_LINE = "malformed_line"
UNKNOWN_TYPE = "unknown_type"
DUPLICATE_KEY = "duplicate_key"
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    UNKNOWN_TYPE,
    DUPLICATE_KEY,
    MISSING_KEY,
    EXTRA_KEY,
    TYPE_MISMATCH,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_QUOTED_RE = {
    '"': re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL),
    "'": re.compile(r"'([^']*)'"),
}
_ESCAPE_RE = re.compile(r"\\(.)", re.DOTALL)
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "$": "$"}
_UNQUOTED_COMMENT_RE = re.compile(r"(?:^|\s)#")

_TYPE_RE = re.compile(r"(?<![\w-])type\s*:\s*(int|bool|url|secret)\b", re.IGNORECASE)
_ANY_TYPE_RE = re.compile(r"(?:^|[#;,|(])\s*type\s*:", re.IGNORECASE)
_OPTIONAL_RE = re.compile(
    r"(?:^|[#;,|(]|(?<![\w-])type\s*:\s*\w+\s)\s*optional\s*(?:$|[#;,|):])", re.IGNORECASE
)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_SENSITIVE_PART_RE = re.compile(r"secret|passw|passphrase|token|credential|private|apikey", re.IGNORECASE)
_WORD_BREAK_RE = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")
_SENSITIVE_WORDS = frozenset(
    {
        "bearer",
        "cert",
        "cookie",
        "cred",
        "creds",
        "dsn",
        "jwt",
        "otp",
        "passcode",
        "pem",
        "pin",
        "pw",
        "salt",
        "session",
        "signature",
    }
)
_SENSITIVE_ENDINGS = ("auth", "key", "keys", "pass", "pwd")
#: ``user:password@host``, ``//token@host`` and ``token=...`` shapes.
_CREDENTIAL_VALUE_RE = re.compile(
    r"(?::|//).*@|(?:pass|pwd|secret|token|key|auth|sig)\w*\s*[=:]", re.IGNORECASE | re.DOTALL
)


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key.

    ``example`` and ``shadowed`` (the values of ignored duplicate definitions)
    are left out of ``repr`` as they may be secret.
    """

    name: str
    type: str
    required: bool
    sensitive: bool
    line: int
    example: str = field(repr=False)
    shadowed: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation.

    ``variable`` is ``""`` for a malformed line and ``line`` is the 1-based
    template line, or ``0`` for an undocumented key.
    """

    kind: str
    variable: str
    line: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvExample:
    """Parsed template: specs in file order and the template's own findings."""

    specs: tuple[EnvKeySpec, ...]
    findings: tuple[EnvContractFinding, ...]


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or a success line."""
        if self.ok:
            return "environment matches .env.example"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests that its value is a secret."""
    if _SENSITIVE_PART_RE.search(name):
        return True
    words = (word.lower().rstrip("0123456789") for word in _WORD_BREAK_RE.split(name))
    return any(word in _SENSITIVE_WORDS or word.endswith(_SENSITIVE_ENDINGS) for word in words)


def _sorted_findings(findings: Iterable[EnvContractFinding]) -> tuple[EnvContractFinding, ...]:
    return tuple(
        sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable, finding.line))
    )


def _unescape(match: re.Match[str]) -> str:
    return _ESCAPES.get(match.group(1), match.group(0))


def _parse_value(raw: str, following: list[str]) -> tuple[str, str, int] | None:
    """Return ``(value, comment, extra_lines)``, or ``None`` when malformed."""
    pattern = _QUOTED_RE.get(raw[:1])
    if pattern is None:
        comment = _UNQUOTED_COMMENT_RE.search(raw)
        if comment is None:
            return raw.strip(), "", 0
        return raw[: comment.start()].strip(), raw[comment.end() :].strip(), 0
    text = raw
    match = pattern.match(text)
    if match is None:
        text = "\n".join([raw, *following])
        match = pattern.match(text)
        if match is None:
            return None
    rest = text[match.end() :].partition("\n")[0].strip()
    if rest and not rest.startswith("#"):
        return None
    value = match.group(1)
    if raw[0] == '"':
        value = _ESCAPE_RE.sub(_unescape, value)
    return value, rest[1:].strip(), match.group(0).count("\n")


def _annotated_type(comment: str) -> str | None:
    """Return the annotated type, or ``None`` when the annotation is unknown."""
    known = [name.lower() for name in _TYPE_RE.findall(comment)]
    if "secret" in known:
        return "secret"
    if known:
        return known[0]
    return None if _ANY_TYPE_RE.search(comment) else UNTYPED


def parse_env_example(text: str) -> EnvExample:
    """Parse ``.env.example`` text; see the module docstring for the format."""
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    lines = re.sub(r"\r\n?", "\n", text.removeprefix(_BOM)).split("\n")
    specs: dict[str, EnvKeySpec] = {}
    findings: list[EnvContractFinding] = []
    index = 0
    while index < len(lines):
        line = lines[index].lstrip()
        index += 1
        number = index
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(line)
        parsed = _parse_value(match.group(2), lines[index:]) if match else None
        if match is None or parsed is None:
            findings.append(
                EnvContractFinding(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        value, comment, extra_lines = parsed
        index += extra_lines
        var_type = _annotated_type(comment)
        if var_type is None:
            findings.append(
                EnvContractFinding(
                    UNKNOWN_TYPE,
                    name,
                    number,
                    f"{name} has an unknown type annotation on line {number}; expected one of {', '.join(TYPES)}",
                )
            )
            var_type = UNTYPED
        sensitive = var_type == "secret" or is_sensitive_name(name)
        first = specs.get(name)
        if first is not None:
            findings.append(
                EnvContractFinding(
                    DUPLICATE_KEY,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {first.line} wins",
                )
            )
            specs[name] = replace(
                first, sensitive=first.sensitive or sensitive, shadowed=(*first.shadowed, value)
            )
            continue
        specs[name] = EnvKeySpec(
            name=name,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            sensitive=sensitive,
            line=number,
            example=value,
        )
    return EnvExample(tuple(specs.values()), _sorted_findings(findings))


def _candidate_values(candidate: object) -> dict[str, str]:
    """Return the set variables as text; errors never quote a value."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"variable name must be a string, got {type(name).__name__}")
        if value is None:
            continue
        if isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            values[name] = str(value)
        else:
            raise TypeError(
                f"value of {name!r} must be a string, number, boolean or None, got {type(value).__name__}"
            )
    return values


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        if "," not in parts.netloc:  # multi-host URLs have no single port
            parts.port  # raises ValueError when out of range or not a number
        return bool(parts.scheme and parts.hostname)
    except ValueError:
        return False


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value.strip())
    return True


def _display(value: str, sensitive: bool, secrets: set[str]) -> str:
    if sensitive or _CREDENTIAL_VALUE_RE.search(value) or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvContractReport:
    """Validate ``candidate`` against the contract in ``example_text``.

    Raises :class:`TypeError` when ``example_text`` is not a string, or
    ``candidate`` is not a mapping of names to strings, numbers, booleans or
    ``None``.
    """
    example = parse_env_example(example_text)
    values = _candidate_values(candidate)
    specs = {spec.name: spec for spec in example.specs}
    findings = list(example.findings)

    secrets = {
        text.strip() for spec in example.specs if spec.sensitive for text in (spec.example, *spec.shadowed)
    }
    for name, value in values.items():
        if specs[name].sensitive if name in specs else is_sensitive_name(name):
            secrets.add(value.strip())
    secrets.discard("")

    for name, spec in specs.items():
        value = values.get(name)
        if value is None:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, name, spec.line, f"{name} is required but not set")
                )
            continue
        if not value and not spec.required:
            continue
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive, secrets) if value else "an empty value"
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, name, spec.line, f"{name} must be a valid {spec.type}, got {shown}"
                )
            )
    for name in values:
        if name not in specs:
            findings.append(
                EnvContractFinding(EXTRA_KEY, name, 0, f"{name!r} is set but not documented in .env.example")
            )
    return EnvContractReport(_sorted_findings(findings))
