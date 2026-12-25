"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library.  :func:`check_env_contract` takes the text of a
``.env.example`` template and a candidate mapping (for example
``os.environ``) and returns a deterministic :class:`EnvCheckReport`.  Nothing
is read from disk or from the process environment.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (quoted values may span lines); an unquoted value ends at a
`` #`` inline comment.  An inline comment may annotate the type::

    PORT=8080 # type: int

The types are :data:`TYPES`; a key without an annotation accepts any string.
The first definition of a key wins.  Every documented key is required.

Findings
--------
Missing keys, type mismatches, malformed lines and unknown annotations are
errors.  Undocumented and duplicate keys are warnings, so pass only the
variables that belong to the application if extras should not be listed.
Findings are sorted by kind in :data:`KINDS` order, then key and line.

Masking
-------
Diagnostics show :data:`MASK` instead of a value when the key is annotated
``secret`` or has an unknown annotation, when its name looks sensitive, when
the value looks like a URL or address carrying credentials or parameters, or
when the value contains a sensitive value held under another key.  Values of
undocumented keys are always masked.  Template lines are never quoted.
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
    "EnvCheckReport",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Fixed replacement for hidden values; it does not reveal their length.
MASK = "********"

#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (
    "malformed_line",
    "unknown_type",
    "missing_key",
    "type_mismatch",
    "extra_key",
    "duplicate_key",
)
_WARNING_KINDS = frozenset({"extra_key", "duplicate_key"})

_INVALID_NAME = "<invalid-name>"
_UNKNOWN = "unknown"
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASS|PWD|KEY|CREDENTIAL|AUTH|PRIVATE|DSN|SALT|CERT|COOKIE|SESSION|SIGNATURE|WEBHOOK"
    r"|DATABASE_URL|DB_URL|CONN(?:ECTION)?_?STR",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvEntry:
    """One documented key.  ``value`` is left out of ``repr``."""

    name: str
    type: str | None
    line: int
    value: str = field(repr=False)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic.

    ``key`` is ``""`` for a malformed line, ``line`` is the 1-based template
    line (``0`` when the finding comes from the candidate alone) and ``value``
    is the candidate value, already masked where necessary, or ``None``.
    """

    kind: str
    severity: str
    key: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvCheckReport:
    """Sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no finding is an error."""
        return all(finding.severity != "error" for finding in self.findings)

    def render(self) -> str:
        """Return the masked report as text, one line per finding."""
        lines = [f"env contract: {'PASS' if self.ok else 'FAIL'}"]
        for finding in self.findings:
            shown = "" if finding.value is None else f" (value: {finding.value!r})"
            lines.append(f"[{finding.severity}] {finding.kind}: {finding.message}{shown}")
        return "\n".join(lines) + "\n"


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` suggests that its value is a secret."""
    return bool(_SENSITIVE_RE.search(name))


def _finding(kind: str, key: str, line: int, message: str, value: str | None = None) -> EnvFinding:
    severity = "warning" if kind in _WARNING_KINDS else "error"
    return EnvFinding(kind, severity, key, line, message, value)


def _closing_quote(text: str, quote: str) -> int:
    """Return the index of the closing ``quote`` in ``text``, or ``-1``."""
    index = 0
    while index < len(text):
        if text[index] == "\\" and quote == '"':
            index += 2
            continue
        if text[index] == quote:
            return index
        index += 1
    return -1


def _unescape(value: str) -> str:
    escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
    return re.sub(r"\\(.)", lambda match: escapes.get(match[1], match[0]), value, flags=re.DOTALL)


def parse_env_example(text: str) -> tuple[tuple[EnvEntry, ...], tuple[EnvFinding, ...]]:
    """Return every definition in ``text`` and the syntax findings.

    Definitions are in file order, duplicates included.  An annotation that is
    not in :data:`TYPES` yields an entry of type ``"unknown"``.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    entries: list[EnvEntry] = []
    findings: list[EnvFinding] = []
    lines = text.removeprefix(_BOM).splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        number = index + 1
        index += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        malformed = _finding("malformed_line", "", number, f"line {number} is not a valid assignment")
        match = _LINE_RE.fullmatch(line)
        if match is None:
            findings.append(malformed)
            continue
        name, raw = match[1], match[2]
        stripped = raw.strip()
        if stripped[:1] in ('"', "'"):
            quote, body = stripped[0], raw.lstrip()[1:]
            end = _closing_quote(body, quote)
            # A quoted value may continue on later lines (for example a PEM key).
            # Those lines belong to the value and must never be read as keys.
            while end == -1 and index < len(lines):
                body += "\n" + lines[index]
                index += 1
                end = _closing_quote(body, quote)
            rest = body[end + 1 :].strip() if end != -1 else ""
            if end == -1 or (rest and not rest.startswith("#")):
                findings.append(malformed)
                continue
            value = body[:end] if quote == "'" else _unescape(body[:end])
            comment = rest
        else:
            split = re.search(r"\s#", raw)
            value = (raw[: split.start()] if split else raw).strip()
            comment = raw[split.start() :].strip() if split else ""
        annotation = _TYPE_RE.search(comment)
        var_type = None
        if annotation:
            var_type = annotation[1].lower()
            if var_type not in TYPES:
                var_type = _UNKNOWN
                findings.append(
                    _finding("unknown_type", name, number, f"{name} has an unsupported type annotation")
                )
        entries.append(EnvEntry(name, var_type, number, value))
    return tuple(entries), tuple(findings)


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "secret":
        return bool(value)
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


def _carries_credentials(value: str) -> bool:
    return "@" in value or ("://" in value and ("?" in value or "#" in value))


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvCheckReport:
    """Validate ``candidate`` against ``example_text``; see the module docstring.

    Raises :class:`TypeError` when ``candidate`` is not a mapping of strings to
    strings.  The error never quotes a key or value.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values = dict(candidate)
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in values.items()):
        raise TypeError("candidate keys and values must be strings")
    entries, syntax_findings = parse_env_example(example_text)
    findings = list(syntax_findings)

    documented: dict[str, EnvEntry] = {}
    hidden = {entry.name for entry in entries if entry.type in ("secret", _UNKNOWN)}
    for entry in entries:
        first = documented.setdefault(entry.name, entry)
        if first is not entry:
            findings.append(
                _finding(
                    "duplicate_key",
                    entry.name,
                    entry.line,
                    f"{entry.name} is defined again on line {entry.line}; line {first.line} wins",
                )
            )

    def is_hidden(name: str) -> bool:
        return name in hidden or is_sensitive_name(name)

    secrets = {entry.value for entry in entries if is_hidden(entry.name)}
    secrets |= {value for key, value in values.items() if is_hidden(key) or key not in documented}
    secrets.discard("")

    def shown(name: str, value: str) -> str:
        if is_hidden(name) or _carries_credentials(value) or any(secret in value for secret in secrets):
            return MASK
        return value

    for name, entry in documented.items():
        if name not in values:
            findings.append(_finding("missing_key", name, entry.line, f"{name} is required but not set"))
        elif not _matches_type(values[name], entry.type) and entry.type != _UNKNOWN:
            findings.append(
                _finding(
                    "type_mismatch",
                    name,
                    entry.line,
                    f"{name} is not a valid {entry.type}",
                    shown(name, values[name]),
                )
            )
    for key in values:
        if key in documented:
            continue
        # A key that is not an identifier, or embeds a secret, is not safe to print.
        leaks = any(len(secret) >= 4 and secret in key for secret in secrets)
        name = key if _NAME_RE.fullmatch(key) and not leaks else _INVALID_NAME
        findings.append(_finding("extra_key", name, 0, f"{name} is set but not documented", MASK))

    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.key, finding.line))
    return EnvCheckReport(tuple(findings))
