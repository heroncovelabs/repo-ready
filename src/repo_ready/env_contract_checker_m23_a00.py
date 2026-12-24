"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from the
process environment.  :func:`parse_env_example` turns template text into
:class:`EnvVarSpec` records and :func:`check_env_contract` compares a candidate
mapping with them.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal) or double quoted (``\\"`` and ``\\\\`` are unescaped); ``#`` inside
quotes is part of the value.  An unquoted value ends at a whitespace-preceded
``#``.  The inline comment may annotate the type as ``# type: <name>`` with a
name from :data:`TYPES`.  The first definition of a key wins, and a key is
sensitive if any of its definitions makes it so.  Every documented key is
required.

Types
-----
``int`` is an optionally signed run of ASCII digits; ``bool`` is one of
``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``, ``off`` in any case;
``url`` has a scheme and a host part and no whitespace.  ``secret`` and
unannotated keys accept any string.

Masking
-------
Values of keys annotated ``secret`` or with a sensitive name (see
:func:`is_sensitive_name`) are always shown as :data:`MASK`.  Any other value is
masked too if it contains a sensitive value or an ``@`` (possible URL
credentials).  Parse errors never quote the template.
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
    "EnvExampleParseError",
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

#: Replacement shown instead of a protected value.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"(.*)')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z0-9_|]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "CREDENTIAL",
    "APIKEY",
    "PRIVATE",
    "DSN",
    "DATABASE_URL",
    "CONNECTION_STRING",
)
_SENSITIVE_WORDS = frozenset({"KEY", "PASS", "PWD", "AUTH", "SALT", "COOKIE", "SESSION", "SIGNATURE"})


class EnvExampleParseError(ValueError):
    """A ``.env.example`` line cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable.

    ``type`` is a name from :data:`TYPES` or ``None`` when unannotated.  The
    example ``value`` is left out of ``repr`` so it cannot leak into logs.
    """

    name: str
    type: str | None
    sensitive: bool
    line: int
    value: str = field(repr=False, default="")


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``value`` is the displayable (possibly masked) candidate value of a type
    mismatch, and ``None`` for other kinds.
    """

    kind: str
    variable: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by :data:`KINDS` order, then variable name."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` suggests that its value is confidential."""
    upper = name.upper()
    return any(part in upper for part in _SENSITIVE_PARTS) or not _SENSITIVE_WORDS.isdisjoint(upper.split("_"))


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if text[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.fullmatch(text)
        if match is None:
            raise EnvExampleParseError(line, "unterminated quoted value")
        value, rest = match.group(1), match.group(2).strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleParseError(line, "unexpected text after quoted value")
        if text[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, rest
    # Search the unstripped text so that "KEY= # note" is an empty value.
    comment = re.search(r"\s#", raw)
    if comment is None:
        return text, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    names = {name.lower() for name in _ANNOTATION_RE.findall(comment)}
    if not names:
        return None
    if not names <= set(TYPES):
        raise EnvExampleParseError(line, f"unknown type annotation; expected one of {', '.join(TYPES)}")
    if len(names) > 1:
        raise EnvExampleParseError(line, "conflicting type annotations")
    return names.pop()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleParseError: On a line that is not an assignment, a badly
            quoted value, or an unknown or conflicting type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleParseError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        var_type = _annotation(comment, number)
        sensitive = var_type == "secret" or is_sensitive_name(name)
        first = specs.get(name)
        if first is None:
            specs[name] = EnvVarSpec(name, var_type, sensitive, number, value)
        elif sensitive and not first.sensitive:
            specs[name] = EnvVarSpec(name, first.type, True, first.line, first.value)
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


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the ``.env.example`` text.

    Args:
        example_text: Content of the ``.env.example`` file.
        candidate: Runtime environment as a mapping of names to string values.

    Returns:
        A report of missing keys, undocumented keys and type mismatches.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleParseError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate values must be strings, got {type(value).__name__}")

    def sensitive(name: str) -> bool:
        return specs[name].sensitive if name in specs else is_sensitive_name(name)

    secrets = {value for name, value in candidate.items() if sensitive(name)}
    secrets |= {spec.value for spec in specs.values() if spec.sensitive}
    secrets.discard("")

    findings: list[EnvContractFinding] = []
    for name in sorted(specs.keys() - candidate.keys()):
        findings.append(EnvContractFinding(MISSING_KEY, name, f"{name} is required but not set"))
    for name in sorted(candidate.keys() - specs.keys()):
        findings.append(EnvContractFinding(EXTRA_KEY, name, f"{name} is not documented in .env.example"))
    for name in sorted(specs.keys() & candidate.keys()):
        value = candidate[name]
        var_type = specs[name].type
        if _matches_type(value, var_type):
            continue
        hidden = sensitive(name) or "@" in value or any(secret in value for secret in secrets)
        shown = MASK if hidden else value
        message = f"{name} expects type {var_type}, got {shown!r}"
        findings.append(EnvContractFinding(TYPE_MISMATCH, name, message, shown))
    return EnvContractReport(tuple(findings))
