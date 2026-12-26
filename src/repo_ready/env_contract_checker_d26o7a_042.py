"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvVar` records; :func:`check_env_contract` compares
a candidate mapping with them and returns a :class:`ContractResult`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(no escape sequences); an unquoted value ends at an inline `` #`` comment.
An inline comment ``# type: int|bool|url|secret`` annotates the variable's
type.  Unannotated variables are plain strings.  Every documented variable is
required.  Malformed lines, unterminated quotes and duplicate keys raise
:class:`ValueError`; messages never echo the template value.

Diagnostics
-----------
Missing and extra variables are reported by name.  Type mismatches report the
expected type.  The offending value is echoed only when the variable is neither
secret-annotated nor sensitive-named; otherwise it is replaced by :data:`MASK`.
"""
import re
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple
from urllib.parse import urlsplit

TYPES = ("int", "bool", "url", "secret")
MASK = "****"

_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type:\s*(int|bool|url|secret)\s*$")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(?:^|_)(SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|KEY|PRIVATE|CREDENTIALS?|AUTH)(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVar:
    """A variable declared by a ``.env.example`` template."""

    name: str
    default: str
    type: Optional[str]
    line: int

    @property
    def secret(self) -> bool:
        """True when the value must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its declared type."""

    name: str
    expected: str
    shown: str
    message: str


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`check_env_contract`."""

    missing: Tuple[str, ...]
    extra: Tuple[str, ...]
    type_errors: Tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def format_report(self) -> str:
        """Return a masked, line-based human readable report."""
        if self.ok:
            return "env contract: ok"
        lines = ["env contract: violations found"]
        lines += [f"missing: {name}" for name in self.missing]
        lines += [f"extra: {name}" for name in self.extra]
        lines += [f"type error: {err.message}" for err in self.type_errors]
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when a variable name looks like it holds a credential."""
    return _SENSITIVE_RE.search(name) is not None


def _parse_value(raw: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text[:1] in ("'", '"'):
        end = text.find(text[0], 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value = text[1:end]
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest
    match = _INLINE_COMMENT_RE.search(text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.start() :].strip()


def parse_env_example(text: str) -> Tuple[EnvVar, ...]:
    """Parse ``.env.example`` text into declared variables, in file order."""
    entries = []
    seen = set()
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(raw_line)
        if match is None:
            raise ValueError(f"line {line_no}: malformed entry")
        name = match.group(1)
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate variable {name}")
        seen.add(name)
        value, comment = _parse_value(match.group(2), line_no)
        type_match = _TYPE_RE.search(comment)
        declared = type_match.group(1) if type_match else None
        entries.append(EnvVar(name=name, default=value, type=declared, line=line_no))
    return tuple(entries)


def _type_error(declared: Optional[str], value: str) -> Optional[str]:
    """Return the expected-type label when ``value`` fails ``declared``."""
    if declared is None:
        return None
    if declared == "int":
        return None if _INT_RE.match(value) else "int"
    if declared == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "bool"
    if declared == "url":
        parts = urlsplit(value)
        ok = bool(parts.scheme) and bool(parts.netloc) and value == value.strip()
        return None if ok else "url"
    if declared == "secret":
        return None if value else "secret"
    return None


def check_env_contract(template: str, candidate: Mapping[str, str]) -> ContractResult:
    """Compare ``candidate`` with the variables declared in ``template``.

    A variable is missing when it is absent or ``None`` in ``candidate``.
    Keys absent from the template are extra.  Non-string candidate values raise
    :class:`TypeError`.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    entries = parse_env_example(template)
    declared = {entry.name for entry in entries}

    missing = []
    type_errors = []
    for entry in entries:
        value = candidate.get(entry.name)
        if value is None:
            missing.append(entry.name)
            continue
        if not isinstance(value, str):
            raise TypeError(f"value for {entry.name} must be a str")
        expected = _type_error(entry.type, value)
        if expected is None:
            continue
        shown = MASK if entry.secret else value
        message = f"{entry.name}: expected {expected}, got {shown}"
        type_errors.append(TypeMismatch(entry.name, expected, shown, message))

    extra = sorted(name for name in candidate if name not in declared)
    return ContractResult(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
    )
