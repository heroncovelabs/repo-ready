"""Check a runtime environment mapping against the contract in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env_contract` validates a candidate mapping (for
example ``os.environ``) against it, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be double or single quoted; a ``#`` inside quotes is part of the
  value.  Double-quoted values honour ``\\"``, ``\\\\`` and ``\\n`` escapes.
- An inline comment (``#`` after the value, preceded by whitespace for unquoted
  values) may carry a type annotation ``# type: int`` where the type is one of
  :data:`TYPES` (``str``, ``int``, ``bool``, ``url``, ``secret``).  Keys without
  an annotation are ``str``.
- The word ``optional`` in the inline comment (``# type: url, optional`` or
  ``# optional``) marks the key as not required; all other keys are required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number, never the line's value.

Diagnostics
-----------
Each :class:`EnvDiagnostic` has a ``kind`` from :data:`KINDS`:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

Diagnostics are sorted by kind (in :data:`KINDS` order) and key, so the report
never depends on mapping order.  Values of ``secret``-annotated keys and of keys
whose name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) are
replaced by :data:`MASK` in every message; raw values never reach the report.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Replacement shown for every sensitive value; fixed so it leaks no length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SALT|SESSION_?KEY|DSN",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its ``type`` (from :data:`TYPES`), example value and requiredness."""

    name: str
    type: str = "str"
    example: str = ""
    required: bool = True
    line: int = 0


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a sensitive raw value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """The sorted diagnostics of one :func:`check_env_contract` run."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Render one ``kind: message`` line per diagnostic, or ``"ok"`` when clean."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_NAME.search(name))


def _is_sensitive(name: str, spec: EnvVarSpec | None) -> bool:
    return (spec is not None and spec.type == "secret") or is_sensitive_name(name)


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when it is sensitive."""
    return MASK if _is_sensitive(name, spec) else repr(value)


def _read_quoted(body: str, lineno: int) -> tuple[str, str]:
    """Split a quoted ``body`` into ``(value, rest_after_closing_quote)``."""
    quote = body[0]
    chars: list[str] = []
    index = 1
    while index < len(body):
        char = body[index]
        if quote == '"' and char == "\\" and index + 1 < len(body):
            escaped = body[index + 1]
            chars.append(_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == quote:
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(body: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``.

    An unquoted ``#`` starts a comment only when whitespace precedes it, so
    ``COLOR=#fff`` keeps its value while ``KEY= # type: secret`` is empty.
    """
    stripped = body.strip()
    if stripped[:1] in ("'", '"'):
        value, rest = _read_quoted(stripped, lineno)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"\s#", body.rstrip())
    if match is None:
        return stripped, ""
    return body[: match.start()].strip(), body[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: For a malformed line, a duplicate key or an unknown type.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, body = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(body, lineno)
        annotation = _TYPE_ANNOTATION.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            example=value,
            required=not _OPTIONAL.search(comment),
            line=lineno,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse the ``.env.example`` file at ``path``."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    contract: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract`` (as returned by :func:`parse_env_example`).

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = contract.get(key)
        if spec is None:
            shown = mask_value(key, value)
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key} is not documented in .env.example (value {shown})")
            )
        elif not _matches_type(spec.type, value):
            shown = mask_value(key, value, spec)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key} expected {spec.type}, got {shown}")
            )
    for key, spec in contract.items():
        if spec.required and key not in candidate:
            diagnostics.append(EnvDiagnostic(MISSING, key, f"{key} is required but not set"))
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
