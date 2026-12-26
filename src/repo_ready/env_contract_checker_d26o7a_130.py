"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvSpec` records, :func:`validate_env` compares them with a candidate
mapping, and :func:`check_env_contract` does both.  The process environment is
never read implicitly; pass ``os.environ`` (or a filtered copy) to check it.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal) or double quoted (``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and
``\\$`` escapes) on one line; an unquoted value ends at a `` #`` comment.  The
inline comment may annotate the variable::

    PORT=8080            # type: int
    API_KEY="change me"  # type: secret
    SENTRY_URL=          # type: url, optional
    NICKNAME=            # optional

Types are :data:`TYPES`; an unannotated variable is a plain ``str``.  Every
documented variable is required unless marked ``optional``.  Malformed lines,
unknown types and duplicate keys raise :class:`EnvExampleError`, whose message
gives the line number but never quotes the line.

The candidate
-------------
Values are strings; booleans and numbers are converted to text and ``None``
means unset.  An empty optional variable also counts as unset.  A ``secret``
must be non-empty and a plain ``str`` accepts any text.

Masking
-------
Diagnostics show :data:`MASK` instead of a value when the variable is annotated
``secret`` or has a sensitive name (see :func:`is_sensitive_name`), when the
variable is undocumented, or when the value contains ``@`` (possible URL
credentials) or the value of any sensitive variable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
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
    "EnvExampleError",
    "EnvFinding",
    "EnvReport",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "validate_env",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Fixed-width replacement for hidden values, so not even the length leaks.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_QUOTED_RE = re.compile(r""""((?:[^"\\]|\\.)*)"|'([^']*)'""")
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
#: A comment starts after whitespace, or without it when unambiguous, so that
#: ``KEY=value# type: secret`` cannot silently lose its annotation.
_COMMENT_RE = re.compile(r"^#(?=\s|type\s*:)|(?<=\s)#|#(?=\s+type\s*:)", re.IGNORECASE)
_TYPE_RE = re.compile(r"#\s*(?:optional\b[\s,;]*)?type\s*:\s*([^\s,;#]*)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"#\s*(?:type\s*:\s*[^\s,;#]*[\s,;]*)?\(?optional\b", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
#: Digits separate words too, so ``SIGNING_KEY2`` is recognised.
_SEPARATOR_RE = re.compile(r"[^a-z]+")
_SENSITIVE_PARTS = (
    "passw",
    "passphrase",
    "passcode",
    "pwd",
    "secret",
    "token",
    "credential",
    "authorization",
    "apikey",
    "privatekey",
    "accesskey",
)
_SENSITIVE_SUFFIXES = ("key", "keys", "pass")
_SENSITIVE_WORDS = frozenset(
    {
        "auth",
        "bearer",
        "cookie",
        "creds",
        "dsn",
        "jwt",
        "key",
        "keys",
        "oauth",
        "pass",
        "pat",
        "pin",
        "private",
        "salt",
        "signature",
    }
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be interpreted; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable.

    ``example`` is the raw template value.  It is left out of ``repr`` because
    templates sometimes contain real secrets.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation, safe to print.

    ``line`` is the template line (``0`` for an extra key), ``expected`` the
    documented type (``""`` for an extra key) and ``value`` the already masked
    or quoted runtime value (``""`` for a missing key).
    """

    kind: str
    variable: str
    line: int
    expected: str
    value: str
    message: str


@dataclass(frozen=True)
class EnvReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable name."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        """Whether the candidate satisfies the contract."""
        return not self.findings

    def render(self) -> str:
        """Return a plain-text report with one line per finding."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- {finding.kind}: {finding.message}" for finding in self.findings)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` suggests a credential.

    Matching ignores case, digits and separators and errs towards masking.
    """
    words = [word for word in _SEPARATOR_RE.split(_CAMEL_RE.sub("_", name).lower()) if word]
    joined = "".join(words)
    return (
        any(part in joined for part in _SENSITIVE_PARTS)
        or joined.endswith(_SENSITIVE_SUFFIXES)
        or not _SENSITIVE_WORDS.isdisjoint(words)
    )


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and its trailing comment."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        match = _QUOTED_RE.match(stripped)
        if match is None:
            raise EnvExampleError(line, "unterminated quoted value")
        comment = stripped[match.end() :].strip()
        if comment and not comment.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        if match.group(2) is not None:
            return match.group(2), comment
        value = _ESCAPE_RE.sub(lambda escape: _ESCAPES.get(escape.group(1), escape.group(1)), match.group(1))
        return value, comment
    start = _COMMENT_RE.search(raw)
    if start is None:
        return stripped, ""
    return raw[: start.start()].strip(), raw[start.start() :]


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: For a malformed line, unknown type or duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvSpec] = {}
    for number, raw_line in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        if name in specs:
            raise EnvExampleError(number, f"{name} is already defined on line {specs[name].line}")
        annotation = _TYPE_RE.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        if annotation and var_type not in TYPES:
            raise EnvExampleError(number, f"unknown type for {name}; expected one of {', '.join(TYPES)}")
        required = _OPTIONAL_RE.search(comment) is None
        specs[name] = EnvSpec(name, var_type, required, number, value)
    return tuple(specs.values())


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _candidate_values(candidate: object) -> dict[str, str]:
    """Return the set variables of ``candidate`` as text."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if value is None:
            continue
        if isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            values[name] = str(value)
        else:
            raise TypeError(f"value of {name!r} must be a string, number or boolean, got {type(value).__name__}")
    return values


def _display(spec: EnvSpec, value: str, secrets: set[str]) -> str:
    if spec.sensitive or "@" in value or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def validate_env(specs: Iterable[EnvSpec], candidate: Mapping[str, object]) -> EnvReport:
    """Compare ``candidate`` with ``specs``; see the module docstring.

    Raises:
        TypeError: When ``candidate`` is not a mapping of strings to strings,
            numbers, booleans or ``None``.  The message never contains a value.
    """
    documented = {spec.name: spec for spec in specs}
    values = _candidate_values(candidate)
    secrets = {spec.example for spec in documented.values() if spec.sensitive}
    secrets.update(
        value
        for name, value in values.items()
        if (documented[name].sensitive if name in documented else is_sensitive_name(name))
    )
    secrets.discard("")

    findings: list[EnvFinding] = []
    for name, spec in documented.items():
        value = values.get(name)
        if value is None:
            if spec.required:
                message = f"{name} is required (type {spec.type}) but not set"
                findings.append(EnvFinding(MISSING_KEY, name, spec.line, spec.type, "", message))
            continue
        if (not value and not spec.required) or _matches_type(value, spec.type):
            continue
        shown = _display(spec, value, secrets)
        message = f"{name} is not a valid {spec.type}: {shown}"
        findings.append(EnvFinding(TYPE_MISMATCH, name, spec.line, spec.type, shown, message))
    for name in values:
        if name not in documented:
            message = f"{name!r} is set to {MASK} but not documented in .env.example"
            findings.append(EnvFinding(EXTRA_KEY, name, 0, "", MASK, message))
    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.variable))
    return EnvReport(tuple(findings))


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvReport:
    """Parse ``example_text`` and validate ``candidate`` against it."""
    return validate_env(parse_env_example(example_text), candidate)
