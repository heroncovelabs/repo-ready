"""Check a runtime environment against its annotated ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvKeySpec` records and :func:`check_env_contract` compares a candidate
mapping (for example ``dict(os.environ)``) with them.  The process environment
is never read implicitly.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal) or double quoted (``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and
``\\$`` escapes).  An unquoted value ends at a ``#`` that starts the value or
follows whitespace.

The inline comment may carry ``type: int|bool|url|secret`` and ``optional``, as
in ``PORT=8080  # type: int, optional``.  Keys are required strings by default.
Malformed lines, duplicate keys and unknown or repeated type annotations raise
:class:`ValueError` naming only the line number, never its content.

The check
---------
- ``missing_key``: a required key is absent from the candidate;
- ``extra_key``: the candidate has a key the template does not document;
- ``type_mismatch``: a value does not match its annotation.  ``int`` is an
  optionally signed decimal, ``bool`` one of true/false/1/0/yes/no/on/off in any
  case, ``url`` needs a scheme and a host, and ``secret`` must not be empty.

An optional key set to the empty string counts as unset.  Candidate values are
strings; ``int`` and ``bool`` objects are converted, others raise
:class:`TypeError`.  Findings are sorted by kind in :data:`KINDS` order, then key.

Masking
-------
Only type mismatches show a value.  It is replaced by the fixed :data:`MASK` when
the key is annotated ``secret`` or has a sensitive name, when the value contains
``@`` (possible URL credentials), or when it contains another key's sensitive
value from the candidate or the template.  Values of undocumented keys are never shown.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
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
    "EnvKeySpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations; keys without one are plain strings.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Replacement for sensitive values; its length is unrelated to the value's.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(?:#(.*))?')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'\s*(?:#(.*))?")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_TYPE_RE = re.compile(r"(?<![\w-])type:\s*([^\s,;#)]*)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"(?:^|[#,;]|(?<![\w-])type:\s*\S+)\s*optional\b", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
#: Fragments that are sensitive anywhere, or only at the end of a name segment.
_SENSITIVE_NAME_RE = re.compile(
    r"secret|token|passw|passphrase|passcode|credential|private|authorization"
    r"|(?:pass|pwd|keys?|creds?|auth|dsn|jwt|salt|cookie|(?<![a-z])pin)[0-9]*(?![a-z0-9])"
)


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key; ``type`` is one of :data:`TYPES` or ``"string"``.

    ``example`` is the raw template value and is left out of ``repr``.
    """

    name: str
    line: int
    type: str = "string"
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation; ``line`` is the template line, ``0`` for an extra key."""

    kind: str
    key: str
    line: int
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted, already masked result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or a success line."""
        if self.ok:
            return "environment matches .env.example"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests a secret, such as ``API_KEY`` or ``dbPassword``."""
    return _SENSITIVE_NAME_RE.search(_CAMEL_BOUNDARY_RE.sub("_", name).lower()) is not None


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)``, or ``None`` when quoting is malformed."""
    if raw.startswith('"'):
        match = _DOUBLE_QUOTED_RE.fullmatch(raw)
        if match is None:
            return None
        value = _ESCAPE_RE.sub(lambda found: _ESCAPES.get(found[1], found[1]), match[1])
        return value, match[2] or ""
    if raw.startswith("'"):
        match = _SINGLE_QUOTED_RE.fullmatch(raw)
        return None if match is None else (match[1], match[2] or "")
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw, ""
    return raw[: start.start()].rstrip(), raw[start.end() :]


def _annotated_type(comment: str, line: int) -> str:
    names = _TYPE_RE.findall(comment)
    if not names:
        return "string"
    if len(names) > 1:
        raise ValueError(f"line {line} has more than one type annotation")
    name = names[0].lower()
    if name not in TYPES:
        raise ValueError(f"line {line} has an unknown type annotation; expected one of {', '.join(TYPES)}")
    return name


def parse_env_example(text: str) -> tuple[EnvKeySpec, ...]:
    """Parse template ``text`` in file order; see the module docstring for the syntax."""
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    specs: dict[str, EnvKeySpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parts = _split_value(match[2].strip()) if match else None
        if match is None or parts is None:
            raise ValueError(f"line {number} is not a valid KEY=VALUE assignment")
        name = match[1]
        if name in specs:
            raise ValueError(f"line {number} redefines the key from line {specs[name].line}")
        value, comment = parts
        comment = comment.strip()
        specs[name] = EnvKeySpec(
            name=name,
            line=number,
            type=_annotated_type(comment, number),
            required=_OPTIONAL_RE.search(comment) is None,
            example=value,
        )
    return tuple(specs.values())


def _candidate_text(candidate: object) -> dict[str, str]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (str, int)):
            values[name] = str(value)
        else:
            raise TypeError(f"value of {name!r} must be a string, int or bool, got {type(value).__name__}")
    return values


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError for an invalid port.
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, expected: str) -> bool:
    if expected == "int":
        return _INT_RE.fullmatch(value) is not None
    if expected == "bool":
        return value.lower() in _BOOLEANS
    if expected == "url":
        return _is_url(value)
    if expected == "secret":
        return bool(value)
    return True


def _display(spec: EnvKeySpec, value: str, secrets: set[str]) -> str:
    """Return ``value`` quoted for a message, or :data:`MASK` when it may be sensitive."""
    if spec.sensitive or "@" in value or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvContractReport:
    """Validate ``candidate`` against ``example_text``; see the module docstring."""
    specs = {spec.name: spec for spec in parse_env_example(example_text)}
    values = _candidate_text(candidate)
    secrets = {
        value.strip()
        for name, value in values.items()
        if value.strip() and (specs[name].sensitive if name in specs else is_sensitive_name(name))
    }
    secrets.update(spec.example.strip() for spec in specs.values() if spec.sensitive and spec.example.strip())
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        value = values.get(name)
        if value is None:
            if spec.required:
                message = f"required key {name!r} (line {spec.line}) is not set"
                findings.append(EnvContractFinding(MISSING_KEY, name, spec.line, message))
        elif (value or spec.required) and not _matches_type(value, spec.type):
            message = f"key {name!r} (line {spec.line}) expects {spec.type}, got {_display(spec, value, secrets)}"
            findings.append(EnvContractFinding(TYPE_MISMATCH, name, spec.line, message))
    for name in values:
        if name not in specs:
            message = f"key {name!r} is not documented in .env.example"
            findings.append(EnvContractFinding(EXTRA_KEY, name, 0, message))
    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.key))
    return EnvContractReport(tuple(findings))
