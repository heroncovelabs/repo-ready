"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted findings.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\``, ``\\n`` and
``\\t`` escapes are decoded).  A ``#`` preceded by whitespace after a bare
value, or anything after a closing quote, starts an inline comment.  Inline
comments may carry annotations:

- ``type: int|bool|url|secret`` (default ``str``) declares the value type;
- the word ``optional`` marks the key as not required.

Example::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool; optional
    API_TOKEN=           # type: secret

Malformed lines and unknown types raise :class:`ValueError` naming the line.

Checking
--------
:func:`check_env_contract` reports three kinds of :class:`EnvFinding`:

- ``missing``: a required documented key absent from the candidate mapping;
- ``extra``: a candidate key the contract does not document;
- ``type_mismatch``: a documented key whose value does not parse as its type.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (``SECRET``, ``TOKEN``, ``PASSWORD``, ``KEY``, ...).
Sensitive values are rendered as :data:`MASK` in every finding message, so the
raw value never appears in diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence, Union
from urllib.parse import urlsplit

MASK = "********"

VALID_TYPES = ("str", "int", "bool", "url", "secret")

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGN_RE = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PWD|PASSPHRASE|CREDENTIAL|PRIVATE|"
    r"(?:^|_)(?:API_?)?KEY(?:$|_)|(?:^|_)AUTH(?:$|_)|SALT|COOKIE|SESSION|DSN",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} finding(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics, hiding it entirely when sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {line_no}: unexpected text after quoted value")
                return "".join(chars), rest[1:]
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                nxt = raw[i + 1]
                chars.append(_ESCAPES.get(nxt, "\\" + nxt))
                i += 2
                continue
            chars.append(ch)
            i += 1
        raise ValueError(f"line {line_no}: unterminated quoted value")
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match:
        return raw[: match.start()].rstrip(), raw[match.end() :]
    return raw, ""


def parse_env_example(text: str) -> list[EnvVarSpec]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(stripped)
        if not match or not _KEY_RE.fullmatch(match.group(1)):
            raise ValueError(f"line {line_no}: expected KEY=value")
        name = match.group(1)
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(match.group(2), line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs.append(
            EnvVarSpec(
                name=name,
                default=value,
                type=var_type,
                required=not _OPTIONAL_RE.search(comment),
                line=line_no,
            )
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)
    return True


def check_env_contract(
    contract: Union[str, Sequence[EnvVarSpec]],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract`` (``.env.example`` text or specs)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else list(contract)
    documented = {spec.name: spec for spec in specs}
    findings: list[EnvFinding] = []

    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing", spec.name, f"{spec.name}: required key is missing")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    spec.name,
                    f"{spec.name}: expected {spec.type}, got {shown}",
                )
            )

    for key in candidate:
        if key not in documented:
            shown = mask_value(candidate[key], is_sensitive_name(key))
            findings.append(
                EnvFinding("extra", key, f"{key}: undocumented key (value {shown})")
            )

    findings.sort(key=lambda f: (f.kind, f.key))
    return EnvContractReport(tuple(findings))
