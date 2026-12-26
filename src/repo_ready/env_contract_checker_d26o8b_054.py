"""Check a runtime environment against the contract in a ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvVarSpec` records and :func:`check_env_contract` compares a candidate
mapping (such as ``dict(os.environ)``) with them, returning an
:class:`EnvContractReport`.  Neither function reads files or the process
environment.

The template
------------
Blank lines and lines starting with ``#`` are skipped, so annotations only
count at the end of an assignment.  Every other line must read ``KEY=VALUE``,
optionally prefixed with ``export``:

- an unquoted value ends at a ``#`` that starts the value or follows whitespace;
- a single-quoted value is literal;
- a double-quoted value decodes ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and
  ``\\$``; any other backslash is kept as written.

The inline comment may carry directives, separated from each other and from
prose by ``#``, ``,`` or ``;``:

- ``type: int|bool|url|secret`` declares the type.  Without it the variable is a
  ``string``, which accepts any value;
- ``optional`` allows the variable to be absent or empty.  Every other
  documented variable is required.

For example ``PORT=8080 # type: int, optional``.  Malformed lines, unknown or
repeated types and duplicate keys raise :class:`EnvExampleError`.

The types
---------
``int`` is an optionally signed run of ASCII digits, ``bool`` is one of
``true/false/1/0/yes/no/on/off`` in any case, ``url`` needs a scheme and a host
and contains no whitespace, and ``secret`` is any non-empty text.

Masking
-------
A variable is sensitive when it is annotated ``secret`` or when its name looks
like a credential (see :func:`is_sensitive_name`).  Diagnostics show
:data:`MASK` for a sensitive value and only the length of any other value, so no
raw environment value is ever reported; even ordinary variables can embed
credentials, as in ``https://user:password@host``.  Exceptions name the line or
variable at fault and never quote values or template text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Type of a variable without an annotation.
DEFAULT_TYPE = "string"

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Fixed-width replacement for sensitive values; it does not reveal their length.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'\s*(?:#(.*))?")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(?:#(.*))?')
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "$": "$"}
_DIRECTIVE_SEPARATOR_RE = re.compile(r"[#,;]")
_TYPE_RE = re.compile(r"type\s*:\s*(\S*).*", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NAME_SEPARATOR_RE = re.compile(r"[^A-Za-z0-9]+")
#: Fragments that mark a name as sensitive wherever they occur in it.
_SENSITIVE_FRAGMENTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "PASSCODE",
    "TOKEN",
    "CREDENTIAL",
    "APIKEY",
    "ACCESSKEY",
    "PRIVATEKEY",
)
#: Words too short to match inside other words, compared with whole name parts.
_SENSITIVE_WORDS = frozenset(
    {"AUTH", "COOKIE", "CREDS", "DSN", "KEY", "KEYS", "PASS", "PIN", "PWD", "SALT", "SIGNATURE"}
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be understood.

    ``line`` is its 1-based number.  The message never quotes the line.
    """

    def __init__(self, line: int, reason: str) -> None:
        """Record the offending ``line`` and build the message from ``reason``."""
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``example`` is left out of ``repr``."""

    name: str
    type: str
    required: bool
    sensitive: bool
    line: int
    example: str = field(repr=False)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``kind`` is one of :data:`KINDS` and ``line`` is the template line that
    documents the variable, or ``0`` for an undocumented one.  ``value``
    describes the candidate value without revealing it: :data:`MASK` when it is
    sensitive, its length otherwise, and ``""`` when the variable is missing.
    """

    kind: str
    variable: str
    line: int
    value: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable name."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def render(self) -> str:
        """Return the report as text, one line per finding."""
        if self.ok:
            return "environment contract: ok"
        lines = [f"environment contract: {len(self.findings)} problem(s)"]
        lines.extend(f"[{finding.kind}] {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential.

    The comparison ignores case and understands both ``API_KEY`` and ``apiKey``.
    It prefers masking too much over masking too little.
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    compact = _NAME_SEPARATOR_RE.sub("", name).upper()
    if any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS):
        return True
    words = _NAME_SEPARATOR_RE.split(_CAMEL_BOUNDARY_RE.sub("_", name).upper())
    # Also catches run-together names such as DBPASS.
    return any(word in _SENSITIVE_WORDS or word.endswith("PASS") for word in words)


def _unescape(match: re.Match[str]) -> str:
    """Decode one backslash escape, keeping unknown ones as written."""
    return _ESCAPES.get(match.group(1), match.group(0))


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into the decoded value and its comment."""
    if raw.startswith(("'", '"')):
        double = raw.startswith('"')
        match = (_DOUBLE_QUOTED_RE if double else _SINGLE_QUOTED_RE).fullmatch(raw)
        if match is None:
            raise EnvExampleError(line, "quoted value is unterminated or followed by extra text")
        value = _ESCAPE_RE.sub(_unescape, match.group(1)) if double else match.group(1)
        return value, match.group(2) or ""
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw, ""
    return raw[: start.start()].rstrip(), raw[start.end() :]


def _parse_directives(comment: str, line: int) -> tuple[str, bool]:
    """Return the ``(type, required)`` pair declared by an inline comment."""
    declared: str | None = None
    required = True
    for part in _DIRECTIVE_SEPARATOR_RE.split(comment):
        directive = part.strip()
        if directive.lower() == "optional":
            required = False
            continue
        match = _TYPE_RE.fullmatch(directive)
        if match is None:
            continue
        if declared is not None:
            raise EnvExampleError(line, "more than one type annotation")
        declared = match.group(1).lower()
        if declared not in TYPES:
            raise EnvExampleError(line, f"unknown type annotation, expected one of {', '.join(TYPES)}")
    return declared or DEFAULT_TYPE, required


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in template order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed, has an unknown or repeated
            type annotation, or repeats an earlier key.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "expected a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise EnvExampleError(number, f"{name} is already defined on line {specs[name].line}")
        value, comment = _split_value(match.group(2), number)
        var_type, required = _parse_directives(comment, number)
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=required,
            sensitive=var_type == "secret" or is_sensitive_name(name),
            line=number,
            example=value,
        )
    return tuple(specs.values())


def _is_url(value: str) -> bool:
    """Return whether ``value`` is an absolute URL with a host and valid port."""
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        # Reading ``port`` raises ValueError when it is not a valid port number.
        return bool(parts.scheme and parts.hostname) and (parts.port is None or parts.port >= 0)
    except ValueError:
        return False


def _matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is valid for ``var_type``."""
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _describe_value(value: str, sensitive: bool) -> str:
    """Describe ``value`` without revealing it."""
    return MASK if sensitive else f"<{len(value)} character(s)>"


def _validated_candidate(candidate: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``candidate`` after checking its keys and values."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    checked: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not name:
            raise ValueError("candidate keys must not be empty")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {name!r} must be a string, got {type(value).__name__}")
        checked[name] = value
    return checked


def _validated_ignored(ignore_extra: Iterable[str]) -> frozenset[str]:
    """Return ``ignore_extra`` as a set after checking its items."""
    if isinstance(ignore_extra, (str, bytes)) or not isinstance(ignore_extra, Iterable):
        raise TypeError(f"ignore_extra must be an iterable of names, got {type(ignore_extra).__name__}")
    names = list(ignore_extra)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"ignore_extra names must be strings, got {type(name).__name__}")
    return frozenset(names)


def _check_documented(spec: EnvVarSpec, value: str | None) -> EnvContractFinding | None:
    """Check the candidate ``value`` of one documented variable."""
    if value is None:
        if not spec.required:
            return None
        message = f"{spec.name!r} is required by line {spec.line} but not set"
        return EnvContractFinding(MISSING_KEY, spec.name, spec.line, "", message)
    if _matches_type(value, spec.type) or (not value and not spec.required):
        return None
    shown = _describe_value(value, spec.sensitive)
    message = f"{spec.name!r} must be a valid {spec.type} (line {spec.line}), got {shown}"
    return EnvContractFinding(TYPE_MISMATCH, spec.name, spec.line, shown, message)


def check_env_contract(
    example_text: str,
    candidate: Mapping[str, str],
    *,
    ignore_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Compare ``candidate`` with the contract in ``example_text``.

    Args:
        example_text: Content of the ``.env.example`` file.
        candidate: Variable names mapped to their runtime text values.
        ignore_extra: Names that may be set without being documented, such as
            ``PATH`` when checking a whole process environment.  Documented
            variables are checked regardless.

    Returns:
        A report that depends only on the content of the arguments, not on the
        order of template lines or mapping items, apart from line numbers.

    Raises:
        TypeError: When an argument, key, value or ignored name has the wrong type.
        ValueError: When a candidate key is empty.
        EnvExampleError: When the template is malformed.
    """
    specs = parse_env_example(example_text)
    values = _validated_candidate(candidate)
    ignored = _validated_ignored(ignore_extra)
    findings: list[EnvContractFinding] = []
    for spec in specs:
        finding = _check_documented(spec, values.get(spec.name))
        if finding is not None:
            findings.append(finding)
    for name in values.keys() - {spec.name for spec in specs} - ignored:
        shown = _describe_value(values[name], is_sensitive_name(name))
        message = f"{name!r} is set to {shown} but not documented"
        findings.append(EnvContractFinding(EXTRA_KEY, name, 0, shown, message))
    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.variable))
    return EnvContractReport(tuple(findings))
