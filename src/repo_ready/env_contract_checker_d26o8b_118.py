"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, single-quoted (taken literally) or double-quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).  A ``#`` inside
  quotes is part of the value; for unquoted values a ``#`` that starts the
  value or follows whitespace begins an inline comment.
- An inline comment may carry ``type: int|bool|url|secret`` (untyped entries
  are plain strings) and the word ``optional``; every other entry is required::

      PORT=8080            # type: int
      DEBUG=false          # type: bool, optional
      API_TOKEN=           # type: secret

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Diagnostics
-----------
Diagnostics are sorted by kind (``missing_key``, ``type_mismatch``,
``extra_key``) and then by key.  Values that are ``secret``-annotated, or whose
key looks sensitive (contains ``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``
and similar), are always rendered as :data:`MASK`, so raw secrets never appear
in messages, reprs or formatted reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Tuple, Union
from urllib.parse import urlsplit

MASK = "********"

VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KIND_ORDER = {"missing_key": 0, "type_mismatch": 1, "extra_key": 2}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE_?KEY|"
    r"API_?KEY|ACCESS_?KEY|AUTH|SESSION_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``default`` is hidden from the repr."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: Tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.diagnostics)} problem(s)"]
        lines.extend(f"- {diagnostic}" for diagnostic in self.diagnostics)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if it is sensitive."""
    if secret or is_sensitive_name(name):
        return MASK
    return repr(value)


def parse_env_example(text: str) -> Tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs = []
    seen = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in seen:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        seen.add(key)
        default, comment = _split_value(match.group("rest"), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group("type").lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs.append(
            EnvVarSpec(
                name=key,
                type=var_type,
                required=not _OPTIONAL_RE.search(comment),
                default=default,
            )
        )
    return tuple(specs)


def check_env_contract(
    contract: Union[str, Tuple[EnvVarSpec, ...]],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` against ``.env.example`` text or parsed specs."""
    specs = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    documented = {spec.name: spec for spec in specs}
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    diagnostics = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing_key", spec.name, "required key is not set")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(spec.type, value):
            shown = mask_value(spec.name, value, spec.secret)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch", spec.name, f"expected {spec.type}, got {shown}"
                )
            )
    for key, value in candidate.items():
        if key not in documented:
            diagnostics.append(
                EnvDiagnostic(
                    "extra_key",
                    key,
                    f"undocumented key set to {mask_value(key, value)}",
                )
            )
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.key))
    return EnvContractReport(tuple(diagnostics))


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                index += 1
                chars.append(_ESCAPES.get(rest[index], "\\" + rest[index]))
            else:
                chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.rstrip(), ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True
