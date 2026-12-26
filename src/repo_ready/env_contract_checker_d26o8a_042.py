"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  The inline
comment may carry an annotation::

    PORT=8080              # type: int
    DEBUG="false"          # type: bool
    API_URL=               # type: url
    DB_PASSWORD=           # type: secret
    LOG_FILE=app.log       # optional

``type:`` is one of :data:`TYPES` (default ``"str"``).  Every key is required
unless its inline comment contains the word ``optional``.  A malformed line,
an unknown type or a duplicate key raises :class:`ValueError`; the message
names the line number but never quotes the line.

Diagnostics
-----------
Findings are ``missing``, ``extra`` or ``type_mismatch``, sorted by kind in
:data:`KINDS` order, then key.  Only type mismatches quote the offending
value, and the value is replaced by :data:`MASK` when the key is annotated
``secret`` or its name looks sensitive (see :func:`is_sensitive_name`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Supported annotation types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)

#: Replacement for every masked value; fixed so it leaks no length.
MASK = "****"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|PRIVATE|CREDENTIAL|API_?KEY"
    r"|ACCESS_?KEY|AUTH|(?:^|_)PWD(?:_|$)|(?:^|_)KEY(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from ``.env.example``."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # Example values may hold real secrets; keep them out of reprs.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of one contract check."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Return a plain-text report, one finding per line."""
        if self.ok:
            return "env contract OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(key: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if sensitive."""
    if (spec is not None and spec.sensitive) or is_sensitive_name(key):
        return MASK
    return repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                nxt = raw[i + 1]
                chars.append("\n" if nxt == "n" else nxt)
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    value, sep, comment = raw.partition(" #")
    return value.rstrip(), comment if sep else ""


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
            default=value,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` against ``.env.example`` text or parsed specs."""
    specs = parse_env_example(example) if isinstance(example, str) else example
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING, name, f"{name} is required but not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvContractFinding(
                    EXTRA, name, f"{name} is set but not documented in .env.example"
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.key))
    return EnvContractReport(tuple(findings))
