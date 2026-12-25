"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parseEnvExample` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`checkEnvContract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
  Keys must match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be bare, ``"double quoted"`` (``\\"`` and ``\\\\`` escapes are
  understood) or ``'single quoted'`` (taken literally).  A bare value ends at
  the first ``#`` that starts the value or follows whitespace.
- An inline comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``, e.g. ``PORT=8080  # type: int, optional``.  Untyped keys
  accept any string; keys are required unless marked ``optional``.

Malformed lines and unknown types raise :class:`ValueError` naming only the
line number, so example values never leak into error messages.

Findings
--------
:data:`MISSING` (a required key is absent), :data:`EXTRA` (the candidate has a
key the example does not document) and :data:`TYPE_MISMATCH` (a value does not
satisfy its declared type).  Findings are sorted by kind in :data:`KINDS` order
and then by key, so they never depend on input order.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
looks sensitive (see :func:`isSensitiveName`).  Sensitive values are always
rendered as :data:`MASK`; findings never store raw candidate values, only the
rendered form.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "checkEnvContract",
    "isSensitiveName",
    "maskValue",
    "parseEnvExample",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"^export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|(?:^|_)(?:KEY|PWD|AUTH|SALT)(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example value, optional type and whether it is required."""

    name: str
    example: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or isSensitiveName(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` contains masked values only."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or a success line."""
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def isSensitiveName(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (password, token, key, ...)."""
    return _SENSITIVE_NAME.search(name) is not None


def maskValue(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics: :data:`MASK` when sensitive, else its ``repr``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text starting with ``"``."""
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in "\"\\":
            chars.append(text[index + 1])
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        if text[0] == '"':
            value, rest = _parse_double_quoted(text, line_no)
        else:
            close = text.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = text[1:close], text[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.end() :]


def _annotation(comment: str, line_no: int) -> tuple[str | None, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _TYPE_ANNOTATION.search(comment)
    var_type = None
    if match is not None:
        var_type = match.group(1).lower()
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {match.group(1)!r}; expected one of {TYPES}")
    return var_type, _OPTIONAL.search(comment) is None


def parseEnvExample(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: On a malformed line, invalid or duplicate key, unterminated
            quote or unknown type annotation.
    """
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = _EXPORT.sub("", line, count=1)
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(rest, line_no)
        var_type, required = _annotation(comment, line_no)
        specs.append(EnvVarSpec(key, value, var_type, required, line_no))
    return tuple(specs)


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc) and not any(char.isspace() for char in value)


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return value != ""
    return True


def checkEnvContract(
    example: str | tuple[EnvVarSpec, ...], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text, or specs from :func:`parseEnvExample`.
        candidate: The runtime mapping to check, e.g. ``os.environ``.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    specs = parseEnvExample(example) if isinstance(example, str) else example
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {spec.name: spec for spec in specs}
    findings: list[EnvContractFinding] = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING, spec.name, f"required key {spec.name!r} is not set")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(value, spec.type):
            shown = maskValue(value, spec.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    spec.name,
                    f"key {spec.name!r} expects type {spec.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in documented:
            findings.append(
                EnvContractFinding(EXTRA, key, f"key {key!r} is not documented in .env.example")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))


# Snake-case aliases for call sites that do not use the advertised camelCase names.
parse_env_example = parseEnvExample
check_env_contract = checkEnvContract
