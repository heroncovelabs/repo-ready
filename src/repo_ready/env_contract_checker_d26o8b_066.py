"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into an ordered mapping of
:class:`EnvVarSpec`; :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it and returns a sorted list of
:class:`EnvFinding`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a present value does not match the annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and
``\\n`` escapes are understood).  An inline comment starts at a ``#`` that
begins an unquoted value or follows whitespace, or anywhere after a closing
quote.  An inline comment may carry annotations:

- ``type: int|bool|url|secret`` (default ``str``, which accepts anything);
- ``optional``: the key may be absent from the candidate.  Every other
  documented key is required.

Masking
-------
Values of keys annotated ``type: secret`` or with a sensitive-looking name
(see :func:`is_sensitive_name`) are replaced by :data:`MASK` in every
diagnostic.  Findings never carry raw values, parse errors only cite line
numbers, and the ``repr`` of :class:`EnvVarSpec` omits the example value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

MASK = "***"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "AUTH",
        "CERT",
        "COOKIE",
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
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)
_SENSITIVE_SUBSTRINGS = ("APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "PRIVATE", "SECRET", "TOKEN")
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    upper = name.upper()
    if any(token in _SENSITIVE_TOKENS for token in upper.split("_")):
        return True
    return any(part in upper for part in _SENSITIVE_SUBSTRINGS)


def mask_value(name: str, value: str, spec: Optional[EnvVarSpec] = None) -> str:
    """Return ``value`` as safe to display, masking secrets and sensitive names."""
    if (spec is not None and spec.type == "secret") or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] == "'":
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    elif raw[:1] == '"':
        chars: List[str] = []
        index = 1
        while index < len(raw) and raw[index] != '"':
            char = raw[index]
            if char == "\\" and raw[index + 1 : index + 2] in _DOUBLE_QUOTE_ESCAPES:
                index += 1
                char = _DOUBLE_QUOTE_ESCAPES[raw[index]]
            chars.append(char)
            index += 1
        if index >= len(raw):
            raise ValueError(f"line {lineno}: unterminated double-quoted value")
        value, rest = "".join(chars), raw[index + 1 :]
    else:
        match = _COMMENT_START_RE.search(raw)
        if match is None:
            return raw, ""
        return raw[: match.start()].rstrip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` for malformed lines, duplicate keys and unknown
    type annotations; messages cite the line number but never the value.
    """
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=value assignment")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
            example=value,
        )
    return specs


def load_env_example(path: Union[str, Path]) -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file from disk."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key then kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown!r}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(EnvFinding("extra", name, f"{name}: undocumented key"))
    return sorted(findings, key=lambda finding: (finding.key, finding.kind))


def format_report(findings: List[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
