"""Check a runtime environment against the contract documented in ``.env.example``.

Pure standard library and deterministic: :func:`parse_env_example` turns the
example file into an ordered mapping of :class:`EnvVarSpec`, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning :class:`EnvContractFinding` objects sorted
by kind (:data:`KINDS` order) and then key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Assignments are ``KEY=value`` with an optional ``export`` prefix.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  An
  unquoted value ends at a ``#`` preceded by whitespace.
- An inline comment may carry a type annotation ``# type: <type>`` where
  ``<type>`` is one of :data:`TYPES`.  A trailing ``?`` (``# type: int?``)
  marks the key optional; every other key is required.  Keys without an
  annotation have type ``str`` and accept any value.

Malformed lines raise :class:`ValueError` naming only the line number, so the
example's values never leak into error messages.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Sensitive values are replaced by
:data:`MASK` in every diagnostic, so the raw value never appears in findings,
their ``repr`` or :func:`format_findings` output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "UNDOCUMENTED",
    "EnvContractFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
UNDOCUMENTED = "undocumented"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, UNDOCUMENTED, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement for sensitive values in diagnostics; fixed length so it leaks nothing.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT = re.compile(r"(?:export\s+)?([^=\s]+)\s*=\s*(.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)(\?)?", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|PWD|TOKEN|CREDENTIAL|AUTH|PRIVATE|API_?KEY|ACCESS_?KEY|SIGNING_?KEY",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_VALUE = re.compile(r"[+-]?[0-9]+")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example value, type, whether it is required and its line.

    ``default`` is excluded from ``repr`` so a printed spec never shows an
    example secret.
    """

    name: str
    default: str = field(repr=False)
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` holds masked values only."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return _SENSITIVE_NAME.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``text`` starting after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == '"':
            return "".join(chars), text[index + 1 :]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[text[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the right-hand side of an assignment into ``(value, comment)``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_no)
    elif raw.startswith("'"):
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def _annotation(comment: str, line_no: int) -> tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _TYPE_ANNOTATION.search(comment)
    if match is None:
        return "str", True
    type_name = match.group(1).lower()
    if type_name not in TYPES:
        raise ValueError(f"line {line_no}: unknown type {type_name!r}; expected one of {', '.join(TYPES)}")
    return type_name, match.group(2) is None


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into an ordered mapping of key to :class:`EnvVarSpec`.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown type annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, raw = match.groups()
        if not _KEY.fullmatch(name):
            raise ValueError(f"line {line_no}: invalid key {name!r}")
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name!r} (first defined on line {specs[name].line})")
        value, comment = _split_value(raw, line_no)
        type_name, required = _annotation(comment, line_no)
        specs[name] = EnvVarSpec(name, value, type_name, required, line_no)
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(type_name: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``type_name``, or ``None`` when it is."""
    if type_name == "int" and not _INT_VALUE.fullmatch(value.strip()):
        return "is not an integer"
    if type_name == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return f"is not a boolean ({', '.join(sorted(_BOOL_VALUES))})"
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "is not a URL with a scheme and host"
    if type_name == "secret" and not value:
        return "is empty"
    return None


def check_env_contract(
    contract: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvContractFinding]:
    """Compare ``env`` with ``contract`` (as returned by :func:`parse_env_example`).

    Reports required keys absent from ``env`` (:data:`MISSING`), keys in
    ``env`` the contract does not document (:data:`UNDOCUMENTED`) and values
    that do not match their annotated type (:data:`TYPE_MISMATCH`).  Findings
    are sorted by kind in :data:`KINDS` order, then key; sensitive values are
    masked in every message.
    """
    findings: list[EnvContractFinding] = []
    for name, spec in contract.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING, name, f"{name}: required ({spec.type}) but not set")
                )
            continue
        problem = _type_error(spec.type, env[name])
        if problem is not None:
            shown = mask_value(env[name], spec.sensitive)
            findings.append(
                EnvContractFinding(TYPE_MISMATCH, name, f"{name}: value {shown} {problem} (expected {spec.type})")
            )
    for name in env:
        if name not in contract:
            findings.append(
                EnvContractFinding(UNDOCUMENTED, name, f"{name}: set but not documented in .env.example")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: Iterable[EnvContractFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``"ok"`` when there are none."""
    lines = [f"{finding.kind}: {finding.message}" for finding in findings]
    return "\n".join(lines) if lines else "ok"
