"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template and :func:`check_env_contract` compares a candidate mapping with it,
returning an :class:`EnvContractReport` whose diagnostics mask secrets.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (``\\"`` and ``\\\\`` are escapes inside double quotes); a ``#``
inside quotes is literal.  In an unquoted value a ``#`` preceded by whitespace
starts an inline comment.  An inline comment may annotate the type with
``# type: int|bool|url|secret``.  The first definition of a key wins, but a
``secret`` annotation on any definition of the key applies to it.  Malformed
lines and unknown types raise :class:`EnvExampleError`, which names the line
number only, never its content.

The contract
------------
Every documented key is required.  Candidate keys that are not documented are
extra.  Present values of ``int``, ``bool`` and ``url`` keys are type checked;
``secret`` and unannotated keys accept any string.

Masking
-------
A value is shown as :data:`MASK` when its key is annotated ``secret`` or has a
sensitive name (:func:`is_sensitive_name`), when it contains the value of such a
key, or when it is a URL carrying user information.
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
    "EnvExampleError",
    "EnvVarSpec",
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
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement for a hidden value; its length does not depend on the value.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_COMMENT_RE = re.compile(r"\s#")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PART_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|APIKEY|ACCESSKEY|PRIVATE|DSN"
)
_SENSITIVE_WORDS = frozenset({"KEY", "PASS", "PWD", "AUTH", "SALT", "COOKIE"})
_URL_USERINFO_RE = re.compile(r"//[^/?#]*@")


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; the example ``value`` is kept out of ``repr``."""

    name: str
    value: str = field(repr=False)
    type: str | None
    line: int
    secret: bool


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``line`` is the template line (``0`` for an extra key).  ``value`` is set
    for type mismatches only and is already masked when it is sensitive.
    """

    kind: str
    key: str
    expected_type: str | None
    value: str | None
    line: int
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then key."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the masked report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when the variable name suggests it holds a secret."""
    upper = name.upper()
    if _SENSITIVE_PART_RE.search(upper):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(re.split(r"[^A-Z]+", upper))


def _parse_assignment(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if text[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.match(text)
        if match is None:
            raise EnvExampleError(number, "unterminated quoted value")
        rest = text[match.end() :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(number, "unexpected text after quoted value")
        value = match.group(1)
        if text[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, rest
    # Search the unstripped text so that ``KEY= # note`` is an empty value.
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return text, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed or names an unknown type.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _parse_assignment(match.group(2), number)
        annotation = _TYPE_RE.search(comment)
        var_type = annotation.group(1) if annotation else None
        if var_type is not None and var_type not in TYPES:
            raise EnvExampleError(number, f"type annotation must be one of {'|'.join(TYPES)}")
        secret = var_type == "secret" or is_sensitive_name(name)
        previous = specs.get(name)
        if previous is None:
            specs[name] = EnvVarSpec(name, value, var_type, number, secret)
        elif secret and not previous.secret:
            specs[name] = EnvVarSpec(name, previous.value, previous.type, previous.line, True)
    return specs


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, secret: bool, hidden: set[str]) -> str:
    """Return ``value`` as it may appear in diagnostics."""
    if secret or _URL_USERINFO_RE.search(value) or any(item in value for item in hidden):
        return MASK
    return value


def check_env_contract(example_text: str, environ: Mapping[str, str]) -> EnvContractReport:
    """Validate ``environ`` against the contract in ``example_text``.

    Raises:
        TypeError: When ``example_text`` is not a string, ``environ`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    if not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping, got {type(environ).__name__}")
    for key, value in environ.items():
        if not isinstance(key, str):
            raise TypeError(f"environ keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string, got {type(value).__name__}")

    hidden = {spec.value for spec in specs.values() if spec.secret}
    for key, value in environ.items():
        if specs[key].secret if key in specs else is_sensitive_name(key):
            hidden.add(value)
    hidden.discard("")

    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in environ:
            message = f"{name!r} is required but not set"
            findings.append(EnvContractFinding(MISSING_KEY, name, spec.type, None, spec.line, message))
        elif not _matches_type(environ[name], spec.type):
            shown = _display(environ[name], spec.secret, hidden)
            quoted = shown if shown == MASK else repr(shown)
            message = f"{name!r} expected type {spec.type}, got {quoted}"
            findings.append(EnvContractFinding(TYPE_MISMATCH, name, spec.type, shown, spec.line, message))
    for key in environ:
        if key not in specs:
            message = f"{key!r} is set but not documented in .env.example"
            findings.append(EnvContractFinding(EXTRA_KEY, key, None, None, 0, message))

    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
