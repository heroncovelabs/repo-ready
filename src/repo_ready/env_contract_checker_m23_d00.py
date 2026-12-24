"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it and returns a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
- A value may be wrapped in single or double quotes; a ``#`` inside quotes is
  part of the value.  Unquoted values end at the first `` #``.
- The trailing comment may annotate the key: ``# type: int`` (one of
  ``str``, ``int``, ``bool``, ``url`` or ``secret``; ``str`` is the default)
  and/or the word ``optional``.  Keys are required unless marked optional.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number, never the value.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key that the contract does not document;
- ``type_mismatch``: a value does not match the annotated type.

Values of keys annotated ``secret`` or whose name looks sensitive (``TOKEN``,
``PASSWORD``, ``API_KEY`` ...) are replaced by :data:`MASK` in every message.
Messages for ``missing`` and ``extra`` never include values at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS = (MISSING, EXTRA, TYPE_MISMATCH)

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "******"

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|PRIVATE|AUTH|(?:^|_)KEY$|API_?KEY",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value, rest = raw[1:end], raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:].strip()
    if raw.startswith("#"):
        return "", raw[1:].strip()
    value, sep, comment = raw.partition(" #")
    return value.strip(), comment.strip() if sep else ""


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
            default=value,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def _expected(var_type: str) -> str:
    return "a non-empty secret" if var_type == "secret" else f"type {var_type}"


def check_env_contract(
    spec: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``candidate`` against ``spec``; diagnostics sorted by key, kind."""
    diagnostics: list[Diagnostic] = []
    for name, var in spec.items():
        if name not in candidate:
            if var.required:
                diagnostics.append(
                    Diagnostic(MISSING, name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string")
        if not _matches_type(value, var.type):
            shown = MASK if var.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH, name, f"expected {_expected(var.type)}, got {shown}"
                )
            )
    for name in candidate:
        if name not in spec:
            diagnostics.append(
                Diagnostic(EXTRA, name, "key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda d: (d.key, KINDS.index(d.kind)))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
