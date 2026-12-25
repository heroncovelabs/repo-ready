"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into a list of :class:`EnvSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`Diagnostic`:

- ``missing``: a required key is absent from the candidate;
- ``undocumented``: the candidate holds a key the contract does not declare;
- ``type_mismatch``: a value does not match the declared type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and ``\\n``
escapes).  An inline comment starts at a ``#`` preceded by whitespace outside
quotes, and may carry annotations::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_TOKEN="changeme" # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains ``optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`.

Masking
-------
Diagnostics never carry raw values of secret-annotated keys or of keys whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...); such values
are rendered as :data:`MASK`, which does not reveal their length either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Tuple, Union
from urllib.parse import urlparse

MASK = "********"
TYPES = ("str", "int", "bool", "url", "secret")
BOOL_LITERALS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One key declared in a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` has a ``_``-separated token that looks secret."""
    return any(token in SENSITIVE_TOKENS for token in name.upper().split("_"))


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics, hiding it entirely when sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: List[str] = []
        index = 1
        while index < len(raw) and raw[index] != quote:
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                nxt = raw[index + 1]
                if nxt in _DOUBLE_ESCAPES:
                    chars.append(_DOUBLE_ESCAPES[nxt])
                    index += 2
                    continue
            chars.append(char)
            index += 1
        if index >= len(raw):
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> List[EnvSpec]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: List[EnvSpec] = []
    seen = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        seen.add(name)
        default, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs.append(
            EnvSpec(
                name=name,
                default=default,
                type=var_type,
                required=_OPTIONAL_RE.search(comment) is None,
                line=line_no,
            )
        )
    return specs


def matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is a valid instance of ``var_type``."""
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in BOOL_LITERALS
    if var_type == "url":
        parsed = urlparse(value.strip())
        return bool(parsed.scheme and parsed.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: Union[str, Iterable[EnvSpec]], candidate: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``candidate`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else list(contract)
    declared = {spec.name: spec for spec in specs}
    diagnostics: List[Diagnostic] = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", spec.name, f"{spec.name} is required but not set")
                )
            continue
        value = candidate[spec.name]
        if not matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    spec.name,
                    f"{spec.name} expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in declared:
            shown = mask_value(candidate[name], is_sensitive_name(name))
            diagnostics.append(
                Diagnostic(
                    "undocumented",
                    name,
                    f"{name} is not documented in .env.example (value {shown})",
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.kind))


def format_diagnostics(diagnostics: Iterable[Diagnostic]) -> str:
    """Render diagnostics one per line (``""`` when there are none)."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
