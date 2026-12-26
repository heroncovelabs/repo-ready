"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with that contract and returns a sorted list of
:class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; a duplicate key raises :class:`ValueError`.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t``).  A
  ``#`` inside quotes is part of the value; in an unquoted value a ``#``
  preceded by whitespace starts a comment.
- A trailing comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``.  A trailing
  ``?`` (``# type: int?``) marks the key optional.  Keys without an annotation
  are required strings.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a value does not satisfy its annotated type.

Values of ``secret``-annotated keys and of keys with a sensitive-looking name
(containing ``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY`` and the like) are
replaced with :data:`MASK` in every diagnostic, so raw values never appear.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Tuple, Union
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_ANNOTATION_RE = re.compile(r"\btype:\s*([A-Za-z]+)(\?)?\s*$")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|"
    r"CREDENTIAL|AUTH|SIGNING_?KEY|ENCRYPTION_?KEY",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # Example values may themselves be secrets, so keep them out of repr().
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A single contract violation; ``message`` never holds a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if not match:
            raise ValueError(f"line {lineno}: expected KEY=value")
        name, rest = match.groups()
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: invalid key {name!r}")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(rest, lineno)
        type_name, required = _parse_annotation(comment, lineno)
        specs[name] = EnvVarSpec(
            name=name, type=type_name, required=required, line=lineno, default=value
        )
    return specs


def parse_env_example_file(path: Union[str, Path]) -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file from disk."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    contract: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``env`` against ``contract`` and return sorted diagnostics."""
    diagnostics: List[EnvDiagnostic] = []
    for name, spec in contract.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, f"required {spec.type} key is not set")
                )
            continue
        value = env[name]
        if not _matches_type(spec.type, value):
            shown = _display(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    for name in env:
        if name not in contract:
            shown = _display(env[name], is_sensitive_name(name))
            diagnostics.append(
                EnvDiagnostic("extra", name, f"undocumented key (value {shown})")
            )
    diagnostics.sort(key=lambda d: (_CODE_ORDER[d.code], d.key))
    return diagnostics


def format_report(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics as one line each, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK: environment satisfies the contract"
    return "\n".join(str(d) for d in diagnostics)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> Tuple[str, int]:
    """Read a quoted value; return it and the index just past the closing quote."""
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == quote:
            return "".join(chars), i + 1
        if quote == '"' and ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _parse_annotation(comment: str, lineno: int) -> Tuple[str, bool]:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return "str", True
    type_name = match.group(1).lower()
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"line {lineno}: unsupported type {match.group(1)!r}")
    return type_name, match.group(2) is None


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        return _is_url(value.strip())
    if type_name == "secret":
        return value != ""
    return True


def _is_url(value: str) -> bool:
    if not value or any(ch.isspace() for ch in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)
