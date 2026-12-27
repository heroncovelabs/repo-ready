"""Check a runtime environment against the contract documented in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered tuple of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (such as
``os.environ``) against it and returns an :class:`EnvContractReport`, which
:func:`format_report` renders as plain text.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``, where ``KEY`` is a shell
identifier.  Values may be double quoted (backslash escapes ``\\"``, ``\\\\``,
``\\n`` and ``\\t`` are honoured), single quoted (taken literally) or
unquoted, in which case the value ends at a ``#`` preceded by whitespace.

The inline comment after a value may annotate the variable:

- ``# type: int``, ``bool``, ``url``, ``secret`` or ``str`` sets its type
  (default ``str``);
- the word ``optional`` anywhere in the comment marks it optional, e.g.
  ``# type: int, optional``.  Variables are required otherwise.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`.
Error messages cite line numbers only, never line content.

Findings
--------
- ``missing_key`` (error): a required variable is absent from the candidate;
- ``type_mismatch`` (error): a set value does not match the declared type.
  Empty values of optional variables are not type checked;
- ``extra_key`` (warning): the candidate sets a variable the template does not
  document.

Findings are sorted by kind in :data:`KINDS` order, then key.

Masking
-------
A value is sensitive when its variable is annotated ``secret`` or its name
looks sensitive (see :func:`is_sensitive_name`).  Sensitive values are shown
as :data:`MASK` in every finding, and any sensitive value embedded in another
shown value is replaced with :data:`MASK` as well, so raw secrets never reach
diagnostic output.  Extra keys are reported by name only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported variable types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Replacement shown for every sensitive value.
MASK = "********"

_SEVERITY = {MISSING_KEY: "error", TYPE_MISMATCH: "error", EXTRA_KEY: "warning"}

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_INLINE_COMMENT = re.compile(r"(?:^|\s)#")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}

_INT = re.compile(r"^[+-]?[0-9]+$")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")

_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SECRETS",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
        "TOKENS",
    }
)
_SENSITIVE_SUBSTRINGS = ("APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "SECRET", "TOKEN")


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret.

    True when an ``_``-separated part of the upper-cased name is a sensitive
    word (``KEY``, ``TOKEN``, ``PASSWORD``, ...) or the name contains one of
    ``SECRET``, ``PASSWORD``, ``PASSWD``, ``TOKEN``, ``APIKEY``, ``CREDENTIAL``.
    """
    upper = name.upper()
    if any(part in _SENSITIVE_PARTS for part in upper.split("_")):
        return True
    return any(word in upper for word in _SENSITIVE_SUBSTRINGS)


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in ``.env.example``."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "key": self.key,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings plus the number of documented variables checked."""

    findings: tuple[EnvContractFinding, ...]
    checked: int

    @property
    def ok(self) -> bool:
        return not any(finding.severity == "error" for finding in self.findings)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _split_quoted(rest: str, lineno: int) -> tuple[str, str]:
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            break
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    else:
        raise ValueError(f"line {lineno}: unterminated quoted value")
    remainder = rest[index + 1 :].strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return "".join(chars), remainder[1:].strip()


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ('"', "'"):
        return _split_quoted(rest, lineno)
    match = _INLINE_COMMENT.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    if not isinstance(text, str):
        raise TypeError("env example text must be a string")
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, rest = match.groups()
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs.append(
            EnvVarSpec(
                name=name,
                type=var_type,
                required=_OPTIONAL.search(comment) is None,
                example=value,
                line=lineno,
            )
        )
    return tuple(specs)


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_URL_SCHEME.match(parts.scheme) and parts.netloc)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.match(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return value != ""
    return True


def _finding(kind: str, key: str, message: str) -> EnvContractFinding:
    return EnvContractFinding(kind=kind, key=key, severity=_SEVERITY[kind], message=message)


def check_env_contract(
    example: str | Iterable[EnvVarSpec], environ: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``environ`` against ``example`` (template text or parsed specs)."""
    specs = parse_env_example(example) if isinstance(example, str) else tuple(example)
    if not isinstance(environ, Mapping):
        raise TypeError("environ must be a mapping")
    for key, value in environ.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environ keys and values must be strings")

    documented = {spec.name: spec for spec in specs}
    secrets = sorted(
        {
            value
            for key, value in environ.items()
            if value
            and (documented[key].sensitive if key in documented else is_sensitive_name(key))
        },
        key=lambda secret: (-len(secret), secret),
    )

    def shown(spec: EnvVarSpec, value: str) -> str:
        if spec.sensitive:
            return MASK
        for secret in secrets:
            value = value.replace(secret, MASK)
        return repr(value)

    findings: list[EnvContractFinding] = []
    for spec in specs:
        if spec.name not in environ:
            if spec.required:
                findings.append(
                    _finding(MISSING_KEY, spec.name, f"{spec.name}: required key is not set")
                )
            continue
        value = environ[spec.name]
        if value == "" and not spec.required:
            continue
        if not _matches_type(value, spec.type):
            findings.append(
                _finding(
                    TYPE_MISMATCH,
                    spec.name,
                    f"{spec.name}: expected {spec.type}, got {shown(spec, value)}",
                )
            )
    for key in environ:
        if key not in documented:
            findings.append(
                _finding(EXTRA_KEY, key, f"{key}: not documented in .env.example")
            )

    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.key))
    return EnvContractReport(findings=tuple(findings), checked=len(specs))


def format_report(report: EnvContractReport) -> str:
    """Render ``report`` as plain text, one finding per line plus a summary."""
    lines = [f"{f.severity}: [{f.kind}] {f.message}" for f in report.findings]
    errors = sum(1 for f in report.findings if f.severity == "error")
    warnings = len(report.findings) - errors
    status = "OK" if report.ok else "FAILED"
    lines.append(
        f"{status}: {report.checked} documented key(s), "
        f"{errors} error(s), {warnings} warning(s)"
    )
    return "\n".join(lines) + "\n"
