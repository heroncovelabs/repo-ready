"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).
- An inline comment follows the value: after the closing quote, or after
  whitespace for unquoted values.  It may carry a type annotation
  ``# type: int|bool|url|secret`` and the word ``optional``, e.g.
  ``PORT=8080  # type: int, optional``.  Keys are required unless optional.

Malformed lines raise :class:`ValueError` naming the line number only, so
example values never leak into the error.

Validation
----------
:func:`check_env_contract` reports, sorted by key then kind:

- ``missing``: a required key that is absent or empty;
- ``extra``: a key in the mapping that the contract does not document;
- ``type_mismatch``: a non-empty value that does not match the annotated type.

Masking
-------
Values of ``secret``-annotated keys and of keys with a sensitive name (a
``_``-separated part such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are
rendered as ``***`` in every diagnostic.  Extra keys never show their value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

SUPPORTED_TYPES = ("int", "bool", "url", "secret")
MASK = "***"

SENSITIVE_NAME_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"(?:export\s+)?([^=\s]+)\s*=\s*(.*)")
_INT_RE = re.compile(r"[+-]?\d+")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    line: int
    type: Optional[str] = None
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def is_sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvIssue:
    """A single contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str

    def render(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    """Sorted contract violations for one environment mapping."""

    issues: Tuple[EnvIssue, ...]
    checked: int

    @property
    def ok(self) -> bool:
        return not self.issues

    def render(self) -> str:
        if self.ok:
            return f"OK: {self.checked} documented key(s) satisfied"
        lines = [issue.render() for issue in self.issues]
        lines.append(f"FAILED: {len(self.issues)} issue(s)")
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether any ``_``-separated part of ``name`` looks sensitive."""
    return any(part in SENSITIVE_NAME_PARTS for part in name.upper().split("_"))


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics, hiding it entirely when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: List[str] = []
        index = 1
        while index < len(raw) and raw[index] != quote:
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                index += 1
                char = _ESCAPES.get(raw[index], "\\" + raw[index])
            chars.append(char)
            index += 1
        if index >= len(raw):
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entry = _ENTRY_RE.fullmatch(stripped)
        if entry is None or not _KEY_RE.fullmatch(entry.group(1)):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name = entry.group(1)
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        example, comment = _split_value(entry.group(2), line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(
                f"line {line_no}: unsupported type {var_type!r}; "
                f"expected one of {', '.join(SUPPORTED_TYPES)}"
            )
        specs[name] = EnvVarSpec(
            name=name,
            line=line_no,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            example=example,
        )
    return specs


def load_env_example(path: Union[str, Path]) -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: Optional[str]) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``specs`` and return a sorted report."""
    issues: List[EnvIssue] = []
    for name, spec in specs.items():
        value = env.get(name, "")
        if not value:
            if spec.required:
                state = "empty" if name in env else "not set"
                issues.append(EnvIssue("missing", name, f"required key is {state}"))
            continue
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.is_sensitive)
            issues.append(
                EnvIssue("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    for name in env:
        if name not in specs:
            issues.append(
                EnvIssue("extra", name, "key is not documented in .env.example")
            )
    issues.sort(key=lambda issue: (issue.key, issue.kind))
    return ContractReport(issues=tuple(issues), checked=len(specs))
