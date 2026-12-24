"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning sorted :class:`EnvDiagnostic` entries.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n``
  escapes) or ``'single quoted'`` (literal).  A ``#`` inside quotes is part of
  the value; in an unquoted value a comment starts at whitespace followed by
  ``#``.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES`.  Unannotated keys have type ``str``.
- Every documented key is required unless its inline comment contains the
  word ``optional`` (e.g. ``PORT=8080  # type: int, optional``).

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number; the message never contains the value.

Masking
-------
Values of keys annotated ``# type: secret`` or with a sensitive name (a name
segment such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``; see
:func:`is_sensitive_name`) are replaced with :data:`MASK` in every diagnostic.
Diagnostics for missing and extra keys never include values at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value.
MASK = "***"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_SEGMENTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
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
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``example`` holds the documented value and is excluded from ``repr`` so a
    pasted secret cannot leak through logging the spec.
    """

    name: str
    type: str = "str"
    required: bool = True
    example: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``message`` is safe to print: sensitive values are already masked.
    """

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` has a sensitive ``_``-separated segment (case-insensitive)."""
    return any(segment in _SENSITIVE_SEGMENTS for segment in name.upper().split("_"))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(body: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``body`` starting just after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ('"', "'"):
        quote = raw[0]
        if quote == '"':
            value, rest = _parse_double_quoted(raw[1:], lineno)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {lineno}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, lineno)
        type_name = "str"
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            type_name = annotation.group(1).lower()
            if type_name not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {annotation.group(1)!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            example=value,
            line=lineno,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse the ``.env.example`` file at ``path`` (UTF-8)."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        return _is_valid_url(value.strip())
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``env`` with ``specs`` from :func:`parse_env_example`.

    Reports required keys absent from ``env`` (:data:`MISSING_KEY`), keys in
    ``env`` that ``specs`` does not document (:data:`EXTRA_KEY`) and present
    values that do not match their annotated type (:data:`TYPE_MISMATCH`).

    Returns:
        Diagnostics sorted by kind in :data:`KINDS` order, then key.
    """
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, name, f"required key {name!r} is not set")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects type {spec.type} but got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, name, f"key {name!r} is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; sensitive values stay masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
