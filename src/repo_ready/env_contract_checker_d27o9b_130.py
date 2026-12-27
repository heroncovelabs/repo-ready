"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare or
wrapped in single or double quotes; double-quoted values honour backslash
escapes for ``"`` and ``\\``.  A bare value ends at the first ``#`` preceded by
whitespace, which starts an inline comment.  The inline comment may carry:

- ``type: int|bool|url|secret|str`` -- the value type (default ``str``);
- ``optional`` -- the key may be absent from the runtime environment.

Example::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    API_TOKEN=           # type: secret

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
with the offending line number (never the line's value).

Checking
--------
:func:`check_env_contract` reports, sorted by kind then key:

- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not match the declared type.

Masking
-------
Diagnostics never contain raw values of keys annotated ``type: secret`` or
whose name looks sensitive (see :data:`SENSITIVE_NAME`); such values are shown
as :data:`MASK`.  In other values shown, any embedded secret value from the
candidate and any URL password are replaced by :data:`MASK` as well.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_NAME",
    "TYPES",
    "TYPE_MISMATCH",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: frozenset[str] = frozenset({"str", "int", "bool", "url", "secret"})
#: Replacement shown instead of a sensitive value.
MASK = "***"
#: Key names matching this pattern are treated as secrets.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SESSION|COOKIE|SALT",
    re.IGNORECASE,
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a sensitive raw value."""

    kind: str
    key: str
    message: str


def is_sensitive(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret."""
    return SENSITIVE_NAME.search(name) is not None


def _split_value(rest: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in ('"', "\\"):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: dict[str, EnvEntry] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {line_number}: expected KEY=value")
        if name in entries:
            raise ValueError(f"line {line_number}: duplicate key {name!r}")
        value, comment = _split_value(rest, line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {value_type!r} for {name!r}")
        entries[name] = EnvEntry(
            name=name,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_number,
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme) and parts.netloc)
    return True


def _display(value: str, sensitive: bool, secrets: list[str]) -> str:
    """Return ``value`` safe for diagnostics.

    A sensitive value is replaced by :data:`MASK` entirely; otherwise every
    embedded secret value and any URL password is masked.
    """
    if sensitive:
        return MASK
    for secret in secrets:
        value = value.replace(secret, MASK)
    return re.sub(r"(://[^/:@\s]*:)[^/@\s]*@", rf"\g<1>{MASK}@", value)


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``candidate`` (e.g. ``os.environ``) against ``contract``.

    ``contract`` is ``.env.example`` text or the result of
    :func:`parse_env_example`.  Returns diagnostics sorted by kind (in
    :data:`KINDS` order) then key; an empty list means the candidate conforms.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``contract`` text is malformed.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    # Longest first, so a secret containing another is masked whole.
    secrets = sorted(
        {
            value
            for key, value in candidate.items()
            if value and (entries[key].sensitive if key in entries else is_sensitive(key))
        },
        key=lambda value: (-len(value), value),
    )

    diagnostics: list[Diagnostic] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING_KEY, name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive, secrets)
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"{name}: expected {entry.type}, got {shown!r}",
                )
            )
    for name in candidate:
        if name not in entries:
            diagnostics.append(
                Diagnostic(EXTRA_KEY, name, f"{name}: key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines, or ``ok`` when empty."""
    if not diagnostics:
        return "ok"
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
