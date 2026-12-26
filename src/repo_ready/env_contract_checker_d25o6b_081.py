"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvExampleEntry` records; :func:`check_env_contract`
compares a candidate mapping with those records and returns an
:class:`EnvContractResult`.

Template syntax
---------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE`` with an optional ``export`` prefix.  Values may be single or
double quoted (double quotes honour backslash escapes); an unquoted value ends
at an inline `` #`` comment.  An inline comment of the form
``# type: int|bool|url|secret`` declares the expected type; without one the
type is ``string``.  The first definition of a key wins.  Malformed lines raise
:class:`ValueError` naming only the line number, never its content.

Checks
------
Every key declared in the template is required.  Findings have a ``kind`` in
:data:`KINDS`: ``"missing"`` (declared, absent from the candidate),
``"extra"`` (present in the candidate, undeclared) or ``"type"`` (value does not
match the declared type).

Masking
-------
A value is sensitive when its template type is ``secret`` or its variable name
contains a sensitive word (``PASSWORD``, ``SECRET``, ``TOKEN``, ``KEY``, ...).
Sensitive values are replaced by :data:`MASK` everywhere they could be shown.
Findings never contain the template's own values.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type")
MASK = "********"

_ASSIGN_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type:\s*(int|bool|url|secret)\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = ("true", "false", "1", "0", "yes", "no", "on", "off")
_SENSITIVE_RE = re.compile(
    r"(?:^|_)(?:PASS|PASSWORD|PASSWD|SECRET|TOKEN|KEY|PRIVATE|CREDENTIALS?|AUTH)(?:_|$)"
)


@dataclass(frozen=True)
class EnvExampleEntry:
    """One ``KEY=VALUE`` declaration from a ``.env.example`` template."""

    name: str
    value: str
    type: str
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A contract violation.  ``message`` never contains a raw sensitive value."""

    kind: str
    variable: str
    message: str


@dataclass
class EnvContractResult:
    """Outcome of :func:`check_env_contract`; ``ok`` when there are no findings."""

    findings: List[EnvContractFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> List[EnvContractFinding]:
        return [f for f in self.findings if f.kind == kind]


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name carries a sensitive word."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def mask_value(name: str, value: str, type_: str = "string") -> str:
    """Return ``value`` unchanged, or :data:`MASK` when it is sensitive."""
    if type_ == "secret" or is_sensitive_name(name):
        return MASK
    return value


def _parse_value(raw: str, line: int):
    """Split the right-hand side of an assignment into (value, comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise ValueError(f"line {line}: unterminated quoted value")
        rest = raw[i + 1:].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value")
        return "".join(chars), rest
    idx = raw.find(" #")
    if idx == -1 and raw.startswith("#"):
        idx = 0
    if idx == -1:
        return raw, ""
    return raw[:idx].rstrip(), raw[idx:].strip()


def parse_env_example(text: str) -> Dict[str, EnvExampleEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name."""
    entries: Dict[str, EnvExampleEntry] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {number}: malformed entry")
        name, raw = match.group(1), match.group(2)
        value, comment = _parse_value(raw, number)
        type_match = _TYPE_RE.search(comment)
        type_ = type_match.group(1).lower() if type_match else "string"
        if name not in entries:
            entries[name] = EnvExampleEntry(name, value, type_, number)
    return entries


def _type_error(entry: EnvExampleEntry, value: str) -> Optional[str]:
    """Return an error description when ``value`` breaks ``entry.type``."""
    if entry.type == "int":
        if _INT_RE.fullmatch(value):
            return None
        expected = "an integer"
    elif entry.type == "bool":
        if value.strip().lower() in _BOOL_VALUES:
            return None
        expected = "a boolean"
    elif entry.type == "url":
        parts = urlsplit(value)
        if parts.scheme and parts.netloc and not re.search(r"\s", value):
            return None
        expected = "a URL"
    else:
        return None
    return f"expected {expected}, got {mask_value(entry.name, value, entry.type)!r}"


def check_env_contract(template: str, candidate: Mapping[str, str]) -> EnvContractResult:
    """Compare a candidate environment mapping with a ``.env.example`` text.

    Raises :class:`TypeError` if ``candidate`` is not a mapping or holds a
    non-string value, and :class:`ValueError` for a malformed template.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    entries = parse_env_example(template)
    findings: List[EnvContractFinding] = []
    for name in sorted(entries):
        entry = entries[name]
        if name not in candidate:
            findings.append(
                EnvContractFinding("missing", name, f"{name}: required variable is not set")
            )
            continue
        error = _type_error(entry, candidate[name])
        if error is not None:
            findings.append(EnvContractFinding("type", name, f"{name}: {error}"))
    for name in sorted(candidate):
        if name not in entries:
            findings.append(
                EnvContractFinding("extra", name, f"{name}: variable is not declared in the template")
            )
    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable))
    return EnvContractResult(findings)


def format_result(result: EnvContractResult) -> str:
    """Render findings one per line; ``"OK"`` when there are none."""
    if result.ok:
        return "OK"
    return "\n".join(f"[{f.kind}] {f.message}" for f in result.findings)
