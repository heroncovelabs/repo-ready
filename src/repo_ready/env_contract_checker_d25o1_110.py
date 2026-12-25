"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) against it, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- entries are ``KEY=VALUE``, optionally prefixed with ``export``;
- values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\`` and ``\\n`` escapes are decoded);
- a trailing comment (``# ...`` after whitespace, or after a closing quote)
  may carry an annotation ``type: int|bool|url|secret`` and the word
  ``optional``.  Entries are required unless marked ``optional``; entries
  without a type annotation accept any string.

Malformed lines, unknown types and duplicate keys raise
:class:`EnvExampleError`; its message names the line number, never the value.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value that does not match its declared
type).  Values of ``secret``-typed keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) are replaced with :data:`MASK` in
every message, so raw values never appear in diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Collection, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "Diagnostic",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "****"
TYPES = ("int", "bool", "url", "secret")

_ENTRY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|DSN",
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable: its example value, declared type and line."""

    name: str
    example: str
    type: Optional[str]
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def _split_quoted(rest: str, line_no: int) -> Tuple[str, str]:
    """Split a quoted value from its trailing text; return (value, comment)."""
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == quote:
            trailing = rest[i + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise EnvExampleError(f"line {line_no}: unexpected text after closing quote")
            return "".join(chars), trailing[1:]
        if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[i + 1]])
            i += 2
            continue
        chars.append(ch)
        i += 1
    raise EnvExampleError(f"line {line_no}: unterminated quoted value")


def _split_unquoted(rest: str) -> Tuple[str, str]:
    """Split an unquoted value at the first ``#`` that starts a comment."""
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if match is None:
            raise EnvExampleError(f"line {line_no}: expected KEY=VALUE")
        name, rest = match.groups()
        if name in specs:
            raise EnvExampleError(f"line {line_no}: duplicate key {name}")
        if rest[:1] in ("'", '"'):
            example, comment = _split_quoted(rest, line_no)
        else:
            example, comment = _split_unquoted(rest)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in TYPES:
            raise EnvExampleError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            example=example,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, var_type: Optional[str]) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*$", parts.scheme)) and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allowed_extra: Collection[str] = (),
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; return diagnostics sorted by key and code.

    Keys in ``allowed_extra`` (such as ``PATH`` in a real process environment)
    are not reported as ``extra``.
    """
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(Diagnostic("missing", name, "required key is not set"))
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            diagnostics.append(
                Diagnostic("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    for name in env:
        if name not in specs and name not in allowed_extra:
            shown = _display(env[name], is_sensitive_name(name))
            diagnostics.append(
                Diagnostic("extra", name, f"undocumented key (value {shown})")
            )
    diagnostics.sort(key=lambda d: (d.key, d.code))
    return diagnostics


def format_diagnostics(diagnostics: Collection[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``ok`` when there are none."""
    if not diagnostics:
        return "ok"
    return "\n".join(str(d) for d in diagnostics)
