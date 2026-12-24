"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into a mapping of :class:`EnvSpec` records.
:func:`check_env` compares a candidate mapping (for example ``os.environ``)
with that contract and returns an :class:`EnvCheckReport`.

Template syntax
---------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (double quotes honour backslash escapes); an unquoted value ends
at a `` #`` inline comment.  An inline comment of the form ``# type: T`` sets
the declared type, where ``T`` is one of :data:`TYPES` other than ``string``:
``int``, ``bool``, ``url`` or ``secret``.  Without an annotation a value is an
untyped ``string``.  The first definition of a key wins.

Every documented key is required.  Malformed lines raise :class:`ValueError`
naming the line number only, never its content.

Findings
--------
``missing``: a documented key is absent from the candidate.
``extra``: a candidate key is not documented in the template.
``type``: a present value does not match its declared type.

Masking
-------
Values of secret-annotated keys and of sensitive-named keys (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every message.
Missing and extra findings never include a value.  URL type mismatches do not
echo the value either, since a malformed URL may still carry credentials.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvCheckFinding",
    "EnvCheckReport",
    "EnvSpec",
    "check_env",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Declared types accepted in ``# type:`` annotations (``string`` is implicit).
TYPES = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in the order they are reported.
KINDS = ("missing", "extra", "type")

#: Replacement shown for any masked value.
MASK = "********"

_ANNOTATABLE = ("int", "bool", "url", "secret")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_TYPE_COMMENT_RE = re.compile(r"#\s*type:\s*(\S+)\s*")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "SECRET",
        "SECRETS",
        "TOKEN",
        "TOKENS",
        "PASSWORD",
        "PASSWORDS",
        "PASSWD",
        "PWD",
        "PASS",
        "PRIVATE",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "KEYS",
        "AUTH",
    }
)


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    value: str
    type: str = "string"
    line: int = 0

    @property
    def secret(self) -> bool:
        """True when the value must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvCheckFinding:
    """A single contract violation.  ``message`` never contains a raw secret."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvCheckReport:
    """Sorted findings from :func:`check_env`."""

    findings: tuple[EnvCheckFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no findings."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name has a secret-like token.

    Tokens are the ``_``-separated parts of the upper-cased name, so
    ``API_KEY`` and ``DB_PASSWORD`` match while ``MONKEY`` does not.
    """
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return ``value``, or :data:`MASK` when ``secret`` or the name is sensitive."""
    if secret or is_sensitive_name(name):
        return MASK
    return value


def _parse_quoted(rest: str, lineno: int) -> tuple[str, str]:
    quote = rest[0]
    chars = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if quote == '"' and ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append({"n": "\n", "t": "\t"}.get(nxt, nxt))
            i += 2
            continue
        if ch == quote:
            break
        chars.append(ch)
        i += 1
    else:
        raise ValueError(f"line {lineno}: unterminated quoted value")
    tail = rest[i + 1 :].strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return "".join(chars), tail


def _parse_unquoted(rest: str) -> tuple[str, str]:
    stripped = rest.strip()
    match = _INLINE_COMMENT_RE.search(stripped)
    if match is None:
        return stripped, ""
    value = stripped[: match.start()].strip()
    return value, stripped[match.end() - 1 :].strip()


def _annotated_type(comment: str, lineno: int) -> str:
    if not comment:
        return "string"
    match = _TYPE_COMMENT_RE.fullmatch(comment)
    if match is None:
        return "string"
    declared = match.group(1)
    if declared not in _ANNOTATABLE:
        raise ValueError(f"line {lineno}: unknown type annotation")
    return declared


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of name to :class:`EnvSpec`.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`ValueError` for a malformed line or an unknown type annotation.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: malformed line")
        name, rest = match.group(1), match.group(2)
        if rest.lstrip()[:1] in ('"', "'"):
            value, comment = _parse_quoted(rest.lstrip(), lineno)
        else:
            value, comment = _parse_unquoted(rest)
        declared = _annotated_type(comment, lineno)
        if name not in specs:
            specs[name] = EnvSpec(name=name, value=value, type=declared, line=lineno)
    return specs


def _type_ok(declared: str, value: str) -> bool:
    if declared == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if declared == "bool":
        return value.lower() in _BOOL_WORDS
    if declared == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc) and not re.search(r"\s", value)
    if declared == "secret":
        return value != ""
    return True


def _describe(spec: EnvSpec, value: str) -> str:
    if spec.secret:
        return MASK
    if spec.type == "url":
        return "<redacted>"
    return repr(value)


def check_env(example_text: str, candidate: Mapping[str, str]) -> EnvCheckReport:
    """Compare ``candidate`` with the contract declared in ``example_text``.

    Raises :class:`TypeError` if ``candidate`` is not a mapping of strings to
    strings, and propagates :class:`ValueError` from :func:`parse_env_example`.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")
    specs = parse_env_example(example_text)

    findings: list[EnvCheckFinding] = []
    for name in specs:
        if name not in candidate:
            findings.append(
                EnvCheckFinding("missing", name, f"{name}: required variable is not set")
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvCheckFinding("extra", name, f"{name}: not documented in .env.example")
            )
    for name, spec in specs.items():
        if name not in candidate or spec.type == "string":
            continue
        value = candidate[name]
        if not _type_ok(spec.type, value):
            findings.append(
                EnvCheckFinding(
                    "type",
                    name,
                    f"{name}: expected {spec.type}, got {_describe(spec, value)}",
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.variable))
    return EnvCheckReport(findings=tuple(findings))


def format_report(report: EnvCheckReport) -> str:
    """Render a report as text, one finding per line, with ``OK`` when clean."""
    if report.ok:
        return "OK: environment matches .env.example"
    lines = [f"FAIL: {len(report.findings)} finding(s)"]
    lines.extend(f"[{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
