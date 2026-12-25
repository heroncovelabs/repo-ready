"""Check a runtime environment against the contract documented in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``"double quoted"`` (backslash escapes allowed) or
  ``'single quoted'``.  For unquoted values an inline comment starts at a ``#``
  that begins the value or follows whitespace; inside quotes ``#`` is literal.
- An inline comment may carry an annotation: ``# type: int``, where the type is
  one of ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``.  The
  word ``optional`` anywhere in the inline comment marks the key as optional;
  every other key is required.

Malformed lines raise :class:`ValueError` naming only the line number, so a
secret placeholder never leaks into an error message.

Diagnostics
-----------
- ``missing_key``: a required key is absent from the candidate mapping;
- ``extra_key``: the candidate mapping holds a key the example does not document;
- ``type_mismatch``: a value does not parse as its annotated type.

Values of keys annotated ``secret`` or whose name looks sensitive (``PASSWORD``,
``TOKEN``, ``API_KEY`` ...) are replaced by :data:`MASK` before they reach a
diagnostic, so raw secrets never appear in diagnostic objects or their output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|SIGNING|SALT)"
)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from ``.env.example``."""

    name: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``value`` is already masked when sensitive."""

    code: str
    key: str
    message: str
    value: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests its value is a secret."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _parse_quoted(rest: str, lineno: int) -> Tuple[str, str]:
    """Split ``rest`` (starting with a quote) into its value and the trailing text."""
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if quote == '"' and char == "\\" and i + 1 < len(rest):
            chars.append(_ESCAPES.get(rest[i + 1], "\\" + rest[i + 1]))
            i += 2
            continue
        if char == quote:
            return "".join(chars), rest[i + 1 :]
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        value, trailing = _parse_quoted(rest, lineno)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, trailing[1:].strip()
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            example=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
        )
    return specs


def load_env_example(path: "str | Path") -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted by key, then code."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing_key", name, "required key is not set")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for name in env:
        if name not in specs:
            diagnostics.append(
                Diagnostic(
                    "extra_key",
                    name,
                    "key is not documented in .env.example",
                    mask_value(env[name], is_sensitive_name(name)),
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line; masked values stay masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
