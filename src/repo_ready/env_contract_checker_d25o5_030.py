"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a :class:`ContractReport` of sorted
:class:`Diagnostic` entries:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped
in single or double quotes (double-quoted values honour backslash escapes);
unquoted values end at the first ``#`` preceded by whitespace.  The trailing
comment may carry annotations::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    API_TOKEN=           # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError`; the message names the line number but never its value.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic.
Only ``type_mismatch`` diagnostics quote a value at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping
from urllib.parse import urlsplit

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|API_?KEY"
    r"|ACCESS_?KEY|AUTH|COOKIE|SESSION|SIGNATURE|SALT|DSN",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    example: str
    type: str = "str"
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    """The sorted outcome of :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests its value is a secret."""
    return bool(_SENSITIVE_NAME.search(name))


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the right-hand side of an assignment into (value, comment)."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                escaped = raw[index + 1]
                chars.append({"n": "\n", "t": "\t"}.get(escaped, escaped))
                index += 2
                continue
            if char == quote:
                rest = raw[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {lineno}: unexpected text after quoted value")
                return "".join(chars), rest[1:]
            chars.append(char)
            index += 1
        raise ValueError(f"line {lineno}: unterminated quoted value")
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            example=value,
            type=var_type,
            required=not _OPTIONAL.search(comment),
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``var_type``, or ``None``."""
    if var_type == "int" and not _INT.match(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected bool"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not (parts.scheme and parts.netloc):
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
    ignore_extra: Iterable[str] = (),
) -> ContractReport:
    """Validate ``candidate`` against ``contract`` (specs or example text).

    Keys listed in ``ignore_extra`` are never reported as ``extra``.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    ignored = set(ignore_extra)
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"required {spec.type} variable is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(Diagnostic("type_mismatch", name, f"{reason}, got {shown}"))
    for name in candidate:
        if name not in specs and name not in ignored:
            diagnostics.append(
                Diagnostic("extra", name, "variable is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return ContractReport(tuple(diagnostics))
