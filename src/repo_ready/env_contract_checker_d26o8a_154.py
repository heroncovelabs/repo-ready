"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (``os.environ`` or any
``Mapping[str, str]``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\`` and ``\\n`` escapes).  For unquoted values a ``#`` preceded
  by whitespace starts an inline comment; inside quotes ``#`` is literal.
- An inline comment may annotate the type with ``# type: int|bool|url|secret``
  and mark the key optional with the word ``optional``, for example
  ``PORT=8080  # type: int, optional``.  Keys are required by default and
  untyped keys accept any string.

Diagnostics
-----------
Each :class:`Diagnostic` has a ``code`` of ``missing`` (a required key is
absent), ``extra`` (the candidate has a key the contract does not document;
suppressed with ``allow_extra=True``) or ``type_mismatch``.  Diagnostics are
sorted by key and code.  Values of keys annotated ``secret`` or with a
sensitive name (password, token, secret, API key, ...) are replaced by
:data:`MASK` everywhere they could be shown, so raw values never appear in
diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE_?KEY"
    r"|API_?KEY|ACCESS_?KEY|AUTH",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str = field(repr=False)
    type: str | None = None
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``value`` is already masked when needed."""

    code: str
    key: str
    message: str
    expected_type: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.diagnostics)} problem(s)"]
        lines.extend(f"  [{d.code}] {d.message}" for d in self.diagnostics)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Return a printable form of ``value``, hiding it entirely if sensitive."""
    return MASK if sensitive else repr(value)


def parse_env_example(text: str) -> list[EnvVarSpec]:
    """Parse ``.env.example`` text into specs in file order.

    Raises :class:`ValueError` for malformed lines, unknown types and duplicate
    keys, naming the offending line number.
    """
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs.append(
            EnvVarSpec(
                name=name,
                default=value,
                type=var_type,
                required=not _OPTIONAL_RE.search(comment),
                line=lineno,
            )
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                index += 1
                char = _ESCAPES.get(rest[index], "\\" + rest[index])
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {lineno}: unterminated quoted value")
        trailer = rest[index + 1:].strip()
        if trailer and not trailer.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), trailer[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end():]


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Iterable[EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` and return a sorted report."""
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for name, spec in documented.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                    expected_type=spec.type,
                    value=shown,
                )
            )
    if not allow_extra:
        for name in candidate:
            if name not in documented:
                diagnostics.append(
                    Diagnostic(
                        "extra", name, f"{name}: key is not documented in .env.example"
                    )
                )
    diagnostics.sort(key=lambda d: (d.key, d.code))
    return EnvContractReport(tuple(diagnostics))
