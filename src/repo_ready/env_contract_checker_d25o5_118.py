"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library, no I/O: callers pass the template text and the candidate
mapping (for example ``dict(os.environ)``).  :func:`parse_env_example` turns the
template into :class:`EnvVarSpec` records, :func:`validate_environment` compares
a mapping with them, and :func:`check_env_contract` does both.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Every other line must read
``KEY=VALUE``, optionally prefixed with ``export``::

    PORT=8000            # type: int
    DEBUG="false"        # type: bool, optional
    API_KEY=             # type: secret # issued by the platform team
    GREETING='hi # you'  # optional

- Single-quoted values are literal.  Double-quoted values understand the escapes
  ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and ``\\$``.  Quoted values end on the line
  they start on.
- An unquoted value ends at a ``#`` that starts the value or follows whitespace;
  quote values that begin with ``#``.
- The inline comment is split at ``#`` into sections.  A section starting with
  ``type:`` declares one of :data:`ANNOTATION_TYPES`; without one the variable is
  a ``string``.  Other sections are free text.
- Every documented variable is required unless ``optional`` stands alone in a
  section or directly after the type.

A template that breaks these rules, or defines a key twice, raises
:class:`EnvExampleParseError`.  Example values document the variable; they are
not checked against its type and never stand in for a missing one.

Validation
----------
Findings are of kind ``missing_key``, ``extra_key`` or ``type_mismatch``, sorted
in that order and then by name.  ``int`` is an optionally signed run of ASCII
digits; ``bool`` is one of true/false/1/0/yes/no/on/off in any case; ``url`` needs
a scheme and a host (or, outside web schemes, a path, as in ``sqlite:///app.db``);
``secret`` must not be empty.  An optional variable set to ``""`` counts as unset.

Masking
-------
No finding, report or exception ever contains a raw value.  A value that is
annotated ``secret`` or whose variable name looks sensitive is shown as
:data:`MASK`, which does not even reveal its length; any other value is described
by its length only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleParseError",
    "EnvVarSpec",
    "check_env_contract",
    "describe_value",
    "is_sensitive_name",
    "parse_env_example",
    "validate_environment",
]

#: Types accepted in a ``# type:`` annotation.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
_DEFAULT_TYPE = "string"

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Fixed replacement for every sensitive value.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\n|\r")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "$": "$"}
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_TYPE_RE = re.compile(r"type\s*:\s*([^\s,;]*)[\s,;]*(.*)", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\x00-\x1f\x7f]+")
_WEB_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp", "ftps"})
_EXPECTATIONS = {
    "int": "an integer",
    "bool": "a boolean",
    "url": "a URL",
    "secret": "a non-empty secret",
}

#: Fragments that make a name sensitive wherever they occur in it.
_SENSITIVE_FRAGMENTS = ("SECRET", "PASSWORD", "PASSWD", "PASSPHRASE", "TOKEN", "CREDENTIAL", "APIKEY", "PRIVATE")
#: Words that make a name sensitive only when they stand alone (not ``MONKEY``).
_SENSITIVE_WORDS = frozenset(
    {"KEY", "KEYS", "PASS", "PWD", "PW", "AUTH", "DSN", "CREDS", "CERT", "SALT", "PAT", "PIN", "JWT", "COOKIE"}
)
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


class EnvExampleParseError(ValueError):
    """A malformed ``.env.example`` line; the message never quotes the line."""

    def __init__(self, line: int, reason: str) -> None:
        """Record the 1-based ``line`` and the ``reason`` it was rejected."""
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable called ``name`` probably holds a secret."""
    upper = name.upper()
    if any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS):
        return True
    return any(word.upper() in _SENSITIVE_WORDS for word in _WORD_RE.findall(name))


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``line`` is its 1-based template line.

    ``example`` is the raw template value and is left out of ``repr()``.
    """

    name: str
    type: str = _DEFAULT_TYPE
    required: bool = True
    example: str = field(default="", repr=False)
    line: int = 0

    def __post_init__(self) -> None:
        """Raise :class:`ValueError` for an unusable name or unknown type."""
        if not _NAME_RE.fullmatch(self.name):
            raise ValueError("invalid variable name")
        if self.type != _DEFAULT_TYPE and self.type not in ANNOTATION_TYPES:
            raise ValueError(f"unknown type for {self.name}")

    @property
    def sensitive(self) -> bool:
        """Whether values must be masked, by annotation or by name."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``line`` is the template line, or ``0`` for an undocumented key.  ``actual``
    is the masked description of a mismatched value, or ``""`` otherwise.
    """

    kind: str
    name: str
    line: int
    actual: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of one check, plus the number of documented variables."""

    documented: int
    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the environment satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form of the report."""
        return {
            "ok": self.ok,
            "documented": self.documented,
            "findings": [asdict(finding) for finding in self.findings],
        }

    def render(self) -> str:
        """Return the report as text: a status line, then one line per finding."""
        status = "PASS" if self.ok else "FAIL"
        lines = [f"{status}: {self.documented} documented, {len(self.findings)} finding(s)"]
        lines.extend(f"[{finding.kind}] {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and its inline comment."""
    if raw[:1] in ("'", '"'):
        double = raw[0] == '"'
        match = (_DOUBLE_QUOTED_RE if double else _SINGLE_QUOTED_RE).match(raw)
        if match is None:
            raise EnvExampleParseError(line, "unterminated quoted value")
        rest = raw[match.end() :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleParseError(line, "unexpected text after quoted value")
        value = match.group(1)
        if double:
            value = _ESCAPE_RE.sub(lambda escape: _ESCAPES[escape.group(1)], value)
        return value, rest[1:]
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw, ""
    return raw[: start.start()].rstrip(), raw[start.end() :]


def _parse_comment(comment: str, name: str, line: int) -> tuple[str, bool]:
    """Return the ``(type, required)`` pair declared by an inline comment."""
    declared: str | None = None
    required = True
    for section in comment.split("#"):
        qualifier = section.strip()
        match = _TYPE_RE.fullmatch(qualifier)
        if match is not None:
            if declared is not None:
                raise EnvExampleParseError(line, f"{name} has more than one type annotation")
            declared = match.group(1).lower()
            if declared not in ANNOTATION_TYPES:
                expected = ", ".join(ANNOTATION_TYPES)
                raise EnvExampleParseError(line, f"{name} has an unknown type annotation; expected one of {expected}")
            qualifier = match.group(2)
        if qualifier.lower() == "optional":
            required = False
    return declared or _DEFAULT_TYPE, required


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in template order.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`EnvExampleParseError` when a line is malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"template text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleParseError(number, "expected a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise EnvExampleParseError(number, f"{name} is already defined on line {specs[name].line}")
        value, comment = _split_value(match.group(2), number)
        var_type, required = _parse_comment(comment, name, number)
        specs[name] = EnvVarSpec(name, var_type, required, value, number)
    return tuple(specs.values())


def describe_value(value: str, *, sensitive: bool) -> str:
    """Describe ``value`` for diagnostics without ever quoting it."""
    if sensitive:
        return MASK
    if not value:
        return "an empty value"
    return f"a value of length {len(value)}"


def _is_url(value: str) -> bool:
    """Return whether ``value`` is an absolute URL with a usable target."""
    if not _URL_RE.fullmatch(value):
        return False
    try:
        parts = urlsplit(value)
        # Reading ``port`` validates it: urlsplit() itself accepts any text there.
        has_host = bool(parts.hostname) and (parts.port is None or parts.port >= 0)
    except ValueError:
        return False
    return has_host or (parts.scheme not in _WEB_SCHEMES and not parts.netloc and bool(parts.path.strip("/")))


def _matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is acceptable for ``var_type``."""
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _index_specs(specs: Iterable[EnvVarSpec]) -> dict[str, EnvVarSpec]:
    """Return specs by name, rejecting foreign objects and duplicates."""
    documented: dict[str, EnvVarSpec] = {}
    for spec in specs:
        if not isinstance(spec, EnvVarSpec):
            raise TypeError(f"specs must be EnvVarSpec records, got {type(spec).__name__}")
        if spec.name in documented:
            raise ValueError(f"duplicate spec: {spec.name}")
        documented[spec.name] = spec
    return documented


def _check_environment(environment: Mapping[str, str]) -> None:
    """Raise :class:`TypeError` unless ``environment`` maps strings to strings."""
    if not isinstance(environment, Mapping):
        raise TypeError(f"environment must be a mapping, got {type(environment).__name__}")
    for name, value in environment.items():
        if not isinstance(name, str):
            raise TypeError(f"environment keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {_display_name(name)} must be a string, got {type(value).__name__}")


def _display_name(name: str) -> str:
    """Return ``name``, escaped when it is not a plain identifier."""
    return name if _NAME_RE.fullmatch(name) else ascii(name)


def _check_spec(spec: EnvVarSpec, environment: Mapping[str, str]) -> EnvContractFinding | None:
    """Return the violation of one documented variable, if any."""
    value = environment.get(spec.name)
    if value is None or (not value and not spec.required):
        if not spec.required:
            return None
        message = f"{spec.name} is required (line {spec.line}) but not set"
        return EnvContractFinding(MISSING_KEY, spec.name, spec.line, "", message)
    if _matches_type(value, spec.type):
        return None
    actual = describe_value(value, sensitive=spec.sensitive)
    message = f"{spec.name} must be {_EXPECTATIONS[spec.type]} (line {spec.line}), got {actual}"
    return EnvContractFinding(TYPE_MISMATCH, spec.name, spec.line, actual, message)


def validate_environment(
    specs: Iterable[EnvVarSpec],
    environment: Mapping[str, str],
    *,
    ignored_extras: Iterable[str] = (),
) -> EnvContractReport:
    """Compare ``environment`` with ``specs`` and report every violation.

    ``ignored_extras`` names undocumented variables to tolerate, such as ``PATH``
    when checking a whole process environment.  Raises :class:`TypeError` for
    arguments of the wrong type and :class:`ValueError` for duplicate specs.
    """
    if isinstance(ignored_extras, str):
        raise TypeError("ignored_extras must be an iterable of names, not a string")
    documented = _index_specs(specs)
    _check_environment(environment)
    findings = [
        finding for spec in documented.values() if (finding := _check_spec(spec, environment)) is not None
    ]
    for name in set(environment) - set(documented) - set(ignored_extras):
        message = f"{_display_name(name)} is set but not documented in .env.example"
        findings.append(EnvContractFinding(EXTRA_KEY, name, 0, "", message))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.name))
    return EnvContractReport(len(documented), tuple(findings))


def check_env_contract(
    example_text: str,
    environment: Mapping[str, str],
    *,
    ignored_extras: Iterable[str] = (),
) -> EnvContractReport:
    """Parse ``example_text`` and validate ``environment`` against it."""
    return validate_environment(parse_env_example(example_text), environment, ignored_extras=ignored_extras)
