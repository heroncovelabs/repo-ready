"""Check a runtime environment against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVar` records and
:func:`check_env` compares a candidate mapping (for example ``os.environ``)
with them, returning a :class:`EnvCheckReport`.

Template syntax
---------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE`` with an optional ``export`` prefix.  Values may be single or
double quoted (double quotes honour backslash escapes); an unquoted value ends
at a `` #`` inline comment.  An inline ``# type: T`` annotation declares the
type of the variable, where ``T`` is one of :data:`TYPES`.  Without an
annotation the type is ``string``.  The first definition of a key wins.

Every key in the template is required.  Findings are:

- ``missing``: a template key is absent from the candidate (or is ``None``);
- ``extra``: a candidate key is not documented in the template;
- ``type``: a value does not satisfy the declared type.

Masking
-------
A variable is sensitive when it is annotated ``# type: secret`` or its name
contains one of :data:`SENSITIVE_MARKERS`.  The values of sensitive variables
never appear in any finding message; they are rendered as :data:`MASK`.  The
values of other variables are shown only in ``type`` findings.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type")
SENSITIVE_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "PASS", "KEY", "CREDENTIAL", "PRIVATE", "AUTH")
MASK = "***"

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*(\w+)\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_TRUE_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})


@dataclass(frozen=True)
class EnvVar:
    """A variable documented in a ``.env.example`` template."""

    name: str
    type: str
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvCheckFinding:
    """A single contract violation.  ``variable`` is the key concerned."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvCheckReport:
    """The result of :func:`check_env`; ``ok`` is true when there are no findings."""

    findings: tuple

    @property
    def ok(self):
        return not self.findings


def is_sensitive_name(name):
    """Return True when ``name`` looks like it holds a secret."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def mask_value(value):
    """Return the placeholder shown in place of a sensitive value."""
    return MASK


def _split_value(rest, line_no):
    """Split the text after ``=`` into ``(value, trailing_comment)``."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        buf = []
        i = 1
        while i < len(rest):
            char = rest[i]
            if char == "\\" and quote == '"' and i + 1 < len(rest):
                buf.append(rest[i + 1])
                i += 2
                continue
            if char == quote:
                return "".join(buf), rest[i + 1:].strip()
            buf.append(char)
            i += 1
        raise ValueError(f"line {line_no}: unterminated quoted value")
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.start():].strip()
    return rest, ""


def parse_env_example(text):
    """Parse ``.env.example`` text into a dict mapping names to :class:`EnvVar`.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`ValueError` for malformed lines, unknown ``# type:`` annotations
    or invalid names.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    variables = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(raw)
        if not match:
            raise ValueError(f"line {line_no}: malformed line")
        name, rest = match.group(1), match.group(2)
        _, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        declared = type_match.group(1).lower() if type_match else "string"
        if declared not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {declared!r}")
        if name in variables:
            continue
        secret = declared == "secret" or is_sensitive_name(name)
        variables[name] = EnvVar(name=name, type=declared, secret=secret, line=line_no)
    return variables


def _type_ok(declared, value):
    """Return True when the string ``value`` satisfies the ``declared`` type."""
    if declared == "int":
        return _INT_RE.fullmatch(value) is not None
    if declared == "bool":
        return value.lower() in _TRUE_VALUES | _FALSE_VALUES
    if declared == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc)
    if declared == "secret":
        return value.strip() != ""
    return True


def _as_text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def check_env(template, candidate):
    """Compare ``candidate`` with the ``.env.example`` ``template`` text.

    ``template`` is the text of the file; ``candidate`` is a mapping of names
    to values.  Raises :class:`TypeError` for other argument types.
    Returns an :class:`EnvCheckReport` whose findings are sorted by kind (in
    :data:`KINDS` order) and then by variable name.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    documented = parse_env_example(template)
    findings = []
    for name in sorted(documented):
        var = documented[name]
        if candidate.get(name) is None:
            findings.append(EnvCheckFinding(
                "missing", name, f"{name} is required by .env.example but not set"))
            continue
        text = _as_text(candidate[name])
        if var.type != "string" and not _type_ok(var.type, text):
            shown = MASK if var.secret else repr(text)
            findings.append(EnvCheckFinding(
                "type", name, f"{name} must be a valid {var.type}, got {shown}"))
    for name in sorted(candidate):
        if name not in documented:
            findings.append(EnvCheckFinding(
                "extra", name, f"{name} is not documented in .env.example"))
    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable))
    return EnvCheckReport(findings=tuple(findings))
