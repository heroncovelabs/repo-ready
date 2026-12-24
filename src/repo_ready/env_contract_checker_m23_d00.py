"""Check a runtime environment against the contract in ``.env.example``.

Pure standard library and deterministic.  :func:`parseEnvExample` reads the
template, :func:`checkEnvContract` compares a candidate mapping with it and
returns an :class:`EnvContractReport` whose diagnostics are safe to log.

The template
------------
Blank lines and lines starting with ``#`` are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (double quotes understand ``\\"`` and ``\\\\``); an unquoted value
ends at whitespace followed by ``#``.  A trailing comment may annotate the type
with ``# type: int|bool|url|secret``; unannotated variables accept any string.
When a key is repeated the first definition wins, but the variable is secret if
any of its definitions says so.

Every documented variable is required.  An empty candidate value counts as
present, so it is a type mismatch for ``int``, ``bool`` and ``url``.

Masking
-------
A value is shown as :data:`MASK` when its variable is annotated ``secret`` or
has a sensitive name (see :func:`isSensitiveName`), when it contains the value
of such a variable, or when it is a URL-like string that may embed credentials
(it contains ``@`` or ``?``).  Parse errors quote neither values nor lines.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvDeclaration",
    "EnvExampleError",
    "checkEnvContract",
    "check_env_contract",
    "isSensitiveName",
    "parseEnvExample",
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

#: Replacement for a hidden value; its length reveals nothing.
MASK = "********"

_SENSITIVE_PARTS = (
    "SECRET",
    "TOKEN",
    "PASS",
    "PWD",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "COOKIE",
    "SALT",
    "DSN",
    "CONNECTION_STRING",
)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_COMMENT_RE = re.compile(r"\s#")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f".env.example line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvDeclaration:
    """One documented variable; example values are kept out of ``repr``.

    ``type``, ``line`` and ``value`` come from the first definition.  ``secret``
    is set when any definition is annotated ``secret``, and ``repeated_values``
    holds the example values of later definitions so they can be masked too.
    """

    name: str
    type: str | None
    line: int
    value: str = field(default="", repr=False)
    secret: bool = False
    repeated_values: tuple[str, ...] = field(default=(), repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.secret or isSensitiveName(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation; ``value`` is already masked where required, or ``None``."""

    kind: str
    variable: str
    expected: str | None
    value: str | None
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`checkEnvContract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the environment satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def isSensitiveName(name: str) -> bool:
    """Whether ``name`` suggests a secret (case-insensitive substring match)."""
    upper = name.upper()
    return any(part in upper for part in _SENSITIVE_PARTS)


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = rest.strip()
    if stripped[:1] in ("'", '"'):
        pattern = _DOUBLE_QUOTED_RE if stripped[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.match(stripped)
        if match is None:
            raise EnvExampleError(number, "unterminated quoted value")
        comment = stripped[match.end() :].strip()
        if comment and not comment.startswith("#"):
            raise EnvExampleError(number, "unexpected text after quoted value")
        value = match.group(1)
        if stripped[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, comment
    comment_match = _COMMENT_RE.search(rest)
    if comment_match is None:
        return stripped, ""
    return rest[: comment_match.start()].strip(), rest[comment_match.end() - 1 :]


def _annotation(comment: str, number: int) -> str | None:
    match = _TYPE_RE.search(comment)
    if match is None:
        return None
    name = match.group(1).lower()
    if name not in TYPES:
        # The token is not echoed: it could be a pasted secret.
        raise EnvExampleError(number, f"unknown type annotation; expected one of {', '.join(TYPES)}")
    return name


def parseEnvExample(text: str) -> dict[str, EnvDeclaration]:
    """Parse ``.env.example`` text into declarations keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: For a line that is not an assignment, a badly quoted
            value or an unknown type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    declarations: dict[str, EnvDeclaration] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        var_type = _annotation(comment, number)
        first = declarations.get(name)
        if first is None:
            declarations[name] = EnvDeclaration(name, var_type, number, value, var_type == "secret")
        else:
            declarations[name] = replace(
                first,
                secret=first.secret or var_type == "secret",
                repeated_values=(*first.repeated_values, value),
            )
    return declarations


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
            parts.port  # raises ValueError for a non-numeric or out-of-range port
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def _display(value: str, sensitive: bool, hidden: frozenset[str]) -> str:
    if sensitive or "@" in value or "?" in value or any(secret in value for secret in hidden):
        return MASK
    return value


def checkEnvContract(envExampleText: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` with the contract in ``envExampleText``.

    Findings are sorted by kind in :data:`KINDS` order, then variable name.

    Raises:
        TypeError: When the text is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleError: When the template cannot be parsed.
    """
    declarations = parseEnvExample(envExampleText)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {name!r} must be a string, got {type(value).__name__}")

    secrets = {
        value
        for item in declarations.values()
        if item.sensitive
        for value in (item.value, *item.repeated_values)
    }
    for name, value in candidate.items():
        declaration = declarations.get(name)
        if isSensitiveName(name) or (declaration is not None and declaration.sensitive):
            secrets.add(value)
    hidden = frozenset(secrets - {""})

    findings: list[EnvContractFinding] = []
    for name, declaration in declarations.items():
        if name not in candidate:
            findings.append(
                EnvContractFinding(
                    MISSING_KEY, name, declaration.type, None, f"required variable {name} is missing"
                )
            )
            continue
        value = candidate[name]
        if _matches_type(value, declaration.type):
            continue
        shown = _display(value, declaration.sensitive, hidden)
        findings.append(
            EnvContractFinding(
                TYPE_MISMATCH,
                name,
                declaration.type,
                shown,
                f"variable {name} is not a valid {declaration.type}: {shown!r}",
            )
        )
    for name in candidate:
        if name not in declarations:
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY, name, None, None, f"variable {name} is not documented in .env.example"
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return EnvContractReport(tuple(findings))


# Snake-case aliases.
parse_env_example = parseEnvExample
check_env_contract = checkEnvContract
