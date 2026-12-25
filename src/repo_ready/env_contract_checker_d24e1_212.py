"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvKeySpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n`` escapes are honoured).
  A ``#`` inside quotes is part of the value; an unquoted value ends at a
  leading ``#`` or the first ``#`` preceded by whitespace.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret`` and the word ``optional``, e.g.
  ``PORT=8080  # type: int, optional``.  Keys are required unless marked
  ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line number but never the line's value.

Masking
-------
Diagnostics never contain a raw value of a key that is annotated
``type: secret`` or whose name looks sensitive (a ``_``-separated part such as
``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``); such values are rendered as
:data:`MASK`.  Missing and extra keys are reported by name only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvKeySpec",
    "EnvFinding",
    "parse_env_example",
    "load_env_example",
    "is_sensitive",
    "check_env_contract",
    "format_findings",
]

MASK = "****"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CERT",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PIN",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)
_ENTRY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}
_KIND_ORDER = {"missing": 0, "type_mismatch": 1, "extra": 2}


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    example: str
    type: Optional[str]
    required: bool
    line: int

    def __repr__(self) -> str:
        example = MASK if is_sensitive(self.name, self.type) else self.example
        return (
            f"EnvKeySpec(name={self.name!r}, example={example!r}, "
            f"type={self.type!r}, required={self.required!r}, line={self.line!r})"
        )


@dataclass(frozen=True)
class EnvFinding:
    """A contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive(name: str, type_: Optional[str] = None) -> bool:
    """Return whether values of ``name`` must be masked in diagnostics."""
    if type_ == "secret":
        return True
    parts = {part for part in re.split(r"[^A-Z0-9]+", name.upper()) if part}
    return bool(parts & _SENSITIVE_PARTS)


def _split_value(rest: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                nxt = rest[index + 1]
                if nxt in _DOUBLE_QUOTE_ESCAPES:
                    chars.append(_DOUBLE_QUOTE_ESCAPES[nxt])
                    index += 2
                    continue
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvKeySpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvKeySpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        entry = _ENTRY_RE.match(line)
        if entry is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, rest = entry.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        type_ = type_match.group(1).lower() if type_match else None
        if type_ is not None and type_ not in SUPPORTED_TYPES:
            raise ValueError(
                f"line {line_no}: unknown type {type_!r} for {name}; "
                f"expected one of {', '.join(SUPPORTED_TYPES)}"
            )
        specs[name] = EnvKeySpec(
            name=name,
            example=value,
            type=type_,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def load_env_example(path: Union[str, Path]) -> Dict[str, EnvKeySpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, type_: Optional[str]) -> bool:
    if type_ == "int":
        return _INT_RE.match(value.strip()) is not None
    if type_ == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_ == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvKeySpec], candidate: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``candidate`` against ``specs``; findings sorted by key and kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = MASK if is_sensitive(name, spec.type) else value
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown!r}",
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvFinding("extra", name, f"{name}: key is not documented")
            )
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return findings


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings as one line each, or ``OK`` when there are none."""
    if not findings:
        return "OK"
    return "\n".join(f"[{finding.kind}] {finding.message}" for finding in findings)
