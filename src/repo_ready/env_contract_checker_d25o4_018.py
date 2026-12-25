"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
documented keys from ``.env.example`` text and :func:`check_env_contract`
compares a candidate mapping (for example ``os.environ``) with them, returning
a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"`` and ``\\\\`` escapes are honoured).  A ``#``
  inside quotes is part of the value; an unquoted value ends at ``" #"``.
- A trailing comment may carry a type annotation: ``# type: int``, ``bool``,
  ``url``, ``secret`` or ``str`` (the default).  Appending ``optional``
  (``# type: int optional``) marks the key as not required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
whose message names the line number but never the line content.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (the mapping holds a key the
example does not document) and ``type_mismatch`` (a value does not match its
annotated type).  Diagnostics are sorted by kind in :data:`KINDS` order, then
key.  Values of ``secret``-annotated keys and of keys with a sensitive name
(see :func:`is_sensitive_name`) are replaced by :data:`MASK` everywhere, so a
diagnostic never holds a raw secret.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported annotation types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "******"

_ENTRY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)(\s+optional)?\s*$", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PWD|CREDENTIAL|PRIVATE|AUTH|API_?KEY|(?:^|_)KEY$"
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example value, annotated type and requiredness."""

    name: str
    type: str = "str"
    required: bool = True
    # Example values may be placeholders for secrets; keep them out of repr().
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``API_KEY``, ``DB_PASSWORD``...)."""
    return bool(_SENSITIVE_NAME.search(name.upper()))


def mask_value(value: str, *, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and raw[index + 1 : index + 2] in ('"', "\\"):
                chars.append(raw[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: On a malformed line, a duplicate key or an unknown type.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY.match(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(raw, lineno)
        type_name, required = "str", True
        annotation = _ANNOTATION.search(comment)
        if annotation is not None:
            type_name = annotation.group(1).lower()
            required = annotation.group(2) is None
            if type_name not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {type_name!r} for {name!r}")
        specs[name] = EnvVarSpec(name, type_name, required, value)
    return tuple(specs.values())


def _type_error(type_name: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``type_name``, or ``None`` if it is."""
    if type_name == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if type_name == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if type_name == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with a scheme and host"
    if type_name == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    specs: Iterable[EnvVarSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``env`` with the documented ``specs``.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order) and key.  Sensitive
        values appear only as :data:`MASK`.

    Raises:
        TypeError: When a value in ``env`` is not a string.
    """
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in documented.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, name, f"required key {name!r} is missing")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name!r} must be a string, got {type(value).__name__}")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = mask_value(value, sensitive=spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} has value {shown}: {reason} ({spec.type})",
                    shown,
                )
            )
    for name in env:
        if name not in documented:
            diagnostics.append(
                EnvDiagnostic(EXTRA, name, f"key {name!r} is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
