"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into an
:class:`EnvExample`; :func:`check_env_contract` compares a candidate mapping
with it and returns an :class:`EnvContractReport`.  The process environment is
never read implicitly: pass ``os.environ`` to check it.

The template
------------
Blank lines and lines starting with ``#`` are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal) or double quoted (``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and
``\\$`` are unescaped).  In an unquoted value, ``#`` starts a comment when it is
the first character, follows whitespace or starts a ``# type:`` annotation.
Quoted values must end on the line they start on.

The comment after a value may hold annotations, matched case-insensitively:

- ``# type: int|bool|url|secret`` declares the type.  Without it any string is
  accepted.  An unknown type is reported, and the key is then treated as secret;
- ``# optional`` or ``# type: int, optional`` allows the key to be unset.  All
  other keys are required.

The first definition of a key and the first type on a line win, but a key is
secret when any of its annotations says so or any of its lines is badly quoted.

The candidate
-------------
Names and values must be strings, as in ``os.environ``; anything else raises
:class:`TypeError`.  Types are checked as follows:

- ``int``: decimal digits with an optional sign;
- ``bool``: true/false, 1/0, yes/no or on/off in any case;
- ``url``: a scheme and a host, a valid port if any, and no whitespace;
- ``secret``: any non-empty string.

An optional key set to an empty string counts as unset.

Masking
-------
Only type mismatches quote a value.  :data:`MASK` replaces it when the key is
annotated ``secret`` or has a sensitive name, when the value looks like a URL
with credentials, or when it contains the value of another secret key.  Values
of undocumented keys are always masked, and template text is never quoted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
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

#: Types accepted by the ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement for values that must not be shown.
MASK = "***"

#: Finding kinds, in report order.
MALFORMED_LINE = "malformed_line"
INVALID_ANNOTATION = "invalid_annotation"
DUPLICATE_KEY = "duplicate_key"
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    INVALID_ANNOTATION,
    DUPLICATE_KEY,
    MISSING_KEY,
    EXTRA_KEY,
    TYPE_MISMATCH,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(#.*)?')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'\s*(#.*)?")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#|#(?=\s*type\s*:)", re.IGNORECASE)
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#,;]*)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(
    r"#\s*(?:type\s*:\s*[^\s#,;]+[\s,;]+)?optional(?=\s*(?:$|[#,;]))", re.IGNORECASE
)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_EXPECTED = {
    "int": "an integer",
    "bool": "a boolean",
    "url": "a URL with a scheme and host",
    "secret": "a non-empty secret",
}

#: Fragments that mark a name as sensitive wherever they occur.  Broad on
#: purpose: masking a harmless value is cheaper than leaking a secret.
_SENSITIVE_FRAGMENTS = (
    "PASS",
    "PWD",
    "SECRET",
    "TOKEN",
    "KEY",
    "CRED",
    "AUTH",
    "PRIVATE",
    "CERT",
    "COOKIE",
    "SIGNATURE",
    "BEARER",
    "JWT",
    "SALT",
    "DSN",
    "CONNECTIONSTRING",
)
#: Short words that only mark a name as sensitive as a whole word.
_SENSITIVE_WORDS = frozenset({"PIN", "OTP", "PAT", "PW", "PSK"})
_URL_CREDENTIALS_RE = re.compile(r"//.*@", re.DOTALL)


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key; ``type`` is ``None`` when it is not annotated.

    ``example`` is left out of ``repr`` because templates may hold real secrets.
    """

    name: str
    line: int
    example: str = field(repr=False)
    type: str | None = None
    required: bool = True
    secret: bool = False


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``variable`` is ``""`` when a malformed line has no readable name.  ``line``
    is the 1-based template line, or ``0`` for an undocumented key.  ``value`` is
    the displayable (possibly masked) candidate value, or ``""`` if there is none.
    """

    kind: str
    variable: str
    line: int
    value: str
    message: str


@dataclass(frozen=True)
class EnvExample:
    """Parsed template: specs in file order and the problems found in it."""

    specs: tuple[EnvKeySpec, ...]
    findings: tuple[EnvContractFinding, ...]


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable and line."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def render(self) -> str:
        """Return a deterministic plain-text report without a trailing newline."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} finding(s)"]
        lines.extend(f"- {finding.kind}: {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests that its value is a secret."""
    words = re.split(r"[^A-Z0-9]+", name.upper())
    joined = "".join(words)
    return any(fragment in joined for fragment in _SENSITIVE_FRAGMENTS) or not _SENSITIVE_WORDS.isdisjoint(words)


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)``, or ``None`` when the quoting is broken."""
    raw = raw.strip()
    if raw.startswith('"'):
        match = _DOUBLE_QUOTED_RE.fullmatch(raw)
        if match is None:
            return None
        value = _ESCAPE_RE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(1)), match.group(1))
        return value, match.group(2) or ""
    if raw.startswith("'"):
        match = _SINGLE_QUOTED_RE.fullmatch(raw)
        return None if match is None else (match.group(1), match.group(2) or "")
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw, ""
    return raw[: start.start()].rstrip(), raw[start.start() :].lstrip()


def _sort_findings(findings: list[EnvContractFinding]) -> tuple[EnvContractFinding, ...]:
    return tuple(sorted(findings, key=lambda item: (_KIND_ORDER[item.kind], item.variable, item.line)))


def parse_env_example(text: str) -> EnvExample:
    """Parse ``.env.example`` text; see the module docstring for the format."""
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    specs: dict[str, EnvKeySpec] = {}
    findings: list[EnvContractFinding] = []

    def report(kind: str, name: str, line: int, message: str) -> None:
        findings.append(EnvContractFinding(kind, name, line, "", message))

    for number, line in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            report(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment")
            continue
        name = match.group(1)
        parts = _split_value(match.group(2))
        if parts is None:
            report(MALFORMED_LINE, name, number, f"{name!r} has a badly quoted value on line {number}")
            continue
        value, comment = parts

        annotations = [item.lower() for item in _TYPE_RE.findall(comment)]
        var_type = annotations[0] if annotations else None
        secret = "secret" in annotations or is_sensitive_name(name)
        if var_type is not None and var_type not in TYPES:
            report(
                INVALID_ANNOTATION,
                name,
                number,
                f"{name!r} has an unknown type annotation on line {number}; expected one of {', '.join(TYPES)}",
            )
            var_type = None
            secret = True

        first = specs.get(name)
        if first is not None:
            report(
                DUPLICATE_KEY,
                name,
                number,
                f"{name!r} is defined again on line {number}; line {first.line} wins",
            )
            specs[name] = replace(first, secret=first.secret or secret)
            continue
        specs[name] = EnvKeySpec(
            name=name,
            line=number,
            example=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            secret=secret,
        )
    # A badly quoted line may hide a secret annotation, so assume that it does.
    unreadable = {item.variable for item in findings if item.kind == MALFORMED_LINE}
    return EnvExample(
        tuple(replace(spec, secret=spec.secret or spec.name in unreadable) for spec in specs.values()),
        _sort_findings(findings),
    )


def _is_url(value: str) -> bool:
    if re.search(r"\s", value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError when the port is invalid.
        return bool(parts.scheme and parts.hostname)
    except ValueError:
        return False


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _display(value: str, secret: bool, secret_values: frozenset[str]) -> str:
    """Return ``value`` quoted for a diagnostic, or :data:`MASK`."""
    if secret or _URL_CREDENTIALS_RE.search(value) or any(item in value for item in secret_values):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, environment: Mapping[str, str]) -> EnvContractReport:
    """Check ``environment`` against the contract in ``example_text``.

    Reports template problems, missing required keys, undocumented keys and type
    mismatches.  Raises :class:`TypeError` when the text is not a string or
    ``environment`` is not a mapping of strings to strings.
    """
    example = parse_env_example(example_text)
    if not isinstance(environment, Mapping):
        raise TypeError(f"environment must be a mapping, got {type(environment).__name__}")
    candidate = dict(environment)
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"environment names must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {name!r} must be a string, got {type(value).__name__}")

    specs = {spec.name: spec for spec in example.specs}
    # Keys on badly quoted lines are documented, but nothing else is known about them.
    unreadable = {item.variable for item in example.findings if item.kind == MALFORMED_LINE} - set(specs)
    secret_values = frozenset(
        value
        for name, value in candidate.items()
        if value and (is_sensitive_name(name) or name in unreadable or (name in specs and specs[name].secret))
    )

    findings = list(example.findings)
    for spec in example.specs:
        name = spec.name
        if name not in candidate:
            if spec.required:
                message = f"{name!r} is required by line {spec.line} but not set"
                findings.append(EnvContractFinding(MISSING_KEY, name, spec.line, "", message))
            continue
        value = candidate[name]
        if (not value and not spec.required) or _matches_type(value, spec.type):
            continue
        shown = _display(value, spec.secret, secret_values)
        message = f"{name!r} must be {_EXPECTED[spec.type]}, got {shown}"
        findings.append(EnvContractFinding(TYPE_MISMATCH, name, spec.line, shown, message))
    for name in candidate:
        if name not in specs and name not in unreadable:
            message = f"{name!r} is set to {MASK} but not documented"
            findings.append(EnvContractFinding(EXTRA_KEY, name, 0, MASK, message))
    return EnvContractReport(_sort_findings(findings))
