"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvVarSpec`
entries.  Each non-blank, non-comment line is ``KEY=VALUE`` (an optional
``export`` prefix is allowed).  Values may be single- or double-quoted; an
unquoted value ends at a ``#`` that starts it or follows whitespace.  The
trailing comment may carry annotations::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://x"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every documented key is required unless its comment contains the
word ``optional``.

:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) and returns an :class:`EnvContractReport` of ``missing``,
``extra`` and ``type_mismatch`` diagnostics sorted by kind and key.  Values of
``secret``-typed keys and of keys with sensitive names (``*_PASSWORD``,
``*_TOKEN``, ``*_KEY`` ...) are replaced by :data:`MASK` in every diagnostic,
so raw secrets never reach the output.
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
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "KEY", "APIKEY", "CREDENTIAL", "CREDENTIALS", "AUTH", "PRIVATE"}
)
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    # The example value may be a placeholder secret, so keep it out of reprs.
    default: str = field(default="", repr=False)

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    expected: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether an underscore-separated part of ``name`` marks it as sensitive."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def _split_value(raw: str, line_number: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                chars.append(_DOUBLE_QUOTE_ESCAPES.get(raw[index + 1], "\\" + raw[index + 1]))
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.  Messages cite line numbers, never values.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        if name in specs:
            raise ValueError(f"line {line_number}: duplicate key {name!r}")
        value, comment = _split_value(raw_value, line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {var_type!r} for {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=_OPTIONAL.search(comment) is None,
            default=value,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    allow_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` from :func:`parse_env_example`.

    Keys named in ``allow_extra`` are not reported as undocumented, which
    helps when ``candidate`` is a full process environment.
    """
    allowed = set(allow_extra)
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(EnvDiagnostic(MISSING, name, f"required key {name!r} is not set"))
            continue
        value = candidate[name]
        if _matches_type(value, spec.type):
            continue
        shown = MASK if spec.secret else repr(value)
        diagnostics.append(
            EnvDiagnostic(
                TYPE_MISMATCH,
                name,
                f"key {name!r} expects {spec.type}, got {shown}",
                expected=spec.type,
                value=MASK if spec.secret else value,
            )
        )
    for name in candidate:
        if name not in specs and name not in allowed:
            diagnostics.append(EnvDiagnostic(EXTRA, name, f"key {name!r} is not documented in .env.example"))
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
