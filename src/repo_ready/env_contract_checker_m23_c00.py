"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a :class:`ContractReport` whose issues
are sorted by kind and then key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\`` and ``\\n`` escapes).
- An inline comment follows the value: after the closing quote, or after
  whitespace for unquoted values (``URL=http://x/#anchor`` keeps its ``#``).
- The inline comment may carry a type annotation ``# type: int``, one of
  ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``, and the word
  ``optional`` to mark the key as not required: ``# type: int, optional``.

Malformed lines raise :class:`ValueError` naming the line number, never the
value.

Masking
-------
Diagnostics only ever show a candidate value for a type mismatch, and the value
is replaced by :data:`MASK` when the key is annotated ``secret`` or its name
looks sensitive (see :func:`is_sensitive_name`).  Extra undocumented keys are
reported by name only, and :class:`EnvVarSpec` keeps its example value out of
its ``repr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "VALID_TYPES",
    "ContractIssue",
    "ContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "****"
VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_COMPOUNDS = ("APIKEY", "PASSWORD", "SECRET", "TOKEN")
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}

_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractIssue:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    issues: tuple[ContractIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(issue) for issue in self.issues)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    upper = name.upper()
    if any(part in _SENSITIVE_PARTS for part in upper.split("_")):
        return True
    return any(compound in upper for compound in _SENSITIVE_COMPOUNDS)


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), lineno)
        specs[key] = EnvVarSpec(
            name=key,
            type=_parse_type(comment, lineno),
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            example=value,
        )
    return specs


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``specs`` and return a masked report."""
    issues: list[ContractIssue] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                issues.append(ContractIssue("missing", name, "required key is not set"))
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(spec.type, value):
            shown = MASK if spec.is_secret else repr(value)
            issues.append(
                ContractIssue("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    for name in candidate:
        if name not in specs:
            issues.append(
                ContractIssue("extra", name, "key is not documented in .env.example")
            )
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return ContractReport(tuple(issues))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and inline comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        remainder = rest[end:].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> tuple[str, int]:
    """Read a quoted value starting at ``rest[0]``; return it and the end index."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _parse_type(comment: str, lineno: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str"
    declared = match.group(1).lower()
    if declared not in VALID_TYPES:
        raise ValueError(f"line {lineno}: unknown type annotation {declared!r}")
    return declared


def _matches_type(declared: str, value: str) -> bool:
    if declared == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if declared == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if declared == "url":
        return _is_url(value)
    if declared == "secret":
        return bool(value)
    return True


def _is_url(value: str) -> bool:
    if not value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_SCHEME_RE.fullmatch(parts.scheme)) and bool(parts.netloc)
