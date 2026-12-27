"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvEntry`
declarations.  Supported syntax, one declaration per line:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` or ``export KEY=value``; whitespace around ``=`` is allowed;
- values may be single-quoted (literal) or double-quoted (``\\n``, ``\\t``,
  ``\\"`` and ``\\\\`` escapes); a ``#`` inside quotes is part of the value;
- an unquoted value ends at the first ``#`` preceded by whitespace;
- the trailing comment may carry ``type: int|bool|url|secret|str`` (default
  ``str``) and the word ``optional``.  Every key is required unless marked
  ``optional``.

:func:`check_env_contract` validates a candidate mapping (for example
``dict(os.environ)``) and returns an :class:`EnvContractReport` listing missing
required keys, extra undocumented keys and type mismatches, sorted by kind and
key so the result never depends on input order.

Every value shown in a diagnostic goes through :func:`mask_value`: values of
``secret``-typed keys and of keys with a sensitive name (``PASSWORD``,
``TOKEN``, ``API_KEY`` ...) are replaced by :data:`MASK`, and passwords embedded
in URLs are masked too, so raw secrets never reach the report.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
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
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

MASK = "***"
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_DECLARATION = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_INLINE_COMMENT = re.compile(r"\s#")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
_SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:SECRET|PASSWORD|PASSWD|PWD|TOKEN|KEY|PRIVATE|CREDENTIALS?|AUTH|"
    r"SALT|COOKIE|SESSION|DSN|CERT)S?(?:_|$)",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One ``.env.example`` declaration.

    ``default`` is the example value; it is excluded from ``repr`` so printing
    an entry never shows it.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` only ever holds masked values."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[str, ...]:
        """Return the keys of findings of ``kind``, in report order."""
        return tuple(finding.key for finding in self.findings if finding.kind == kind)

    def format(self) -> str:
        """Render the report as deterministic plain text."""
        if self.ok:
            return "env contract OK"
        lines = [f"{finding.kind}: {finding.message}" for finding in self.findings]
        lines.append(f"env contract violated: {len(self.findings)} finding(s)")
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY`` ...)."""
    return _SENSITIVE_NAME.search(key) is not None


def mask_value(key: str, value: str, entry: EnvEntry | None = None) -> str:
    """Return ``value`` quoted for display, masked when it may be secret."""
    if (entry is not None and entry.sensitive) or is_sensitive_name(key):
        return MASK
    try:
        parts = urlsplit(value)
    except ValueError:
        return repr(value)
    if parts.password:
        netloc = parts.netloc.replace(f":{parts.password}@", f":{MASK}@", 1)
        value = parts._replace(netloc=netloc).geturl()
    return repr(value)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if char == "\\" and quote == '"' and index + 1 < len(raw):
                following = raw[index + 1]
                chars.append(_ESCAPES.get(following, "\\" + following))
                index += 2
                continue
            if char == quote:
                rest = raw[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {line}: unexpected text after quoted value")
                return "".join(chars), rest[1:]
            chars.append(char)
            index += 1
        raise ValueError(f"line {line}: unterminated quoted value")
    if raw.startswith("#"):
        return "", raw[1:]
    match = _INLINE_COMMENT.search(raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a line that is not a declaration, a malformed quoted
            value, an unknown ``type:`` annotation or a duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _DECLARATION.match(stripped)
        if match is None:
            raise ValueError(f"line {line_number}: expected KEY=value")
        key = match.group(1)
        if key in entries:
            raise ValueError(f"line {line_number}: duplicate key {key}")
        value, comment = _split_value(match.group(2), line_number)
        annotation = _TYPE_ANNOTATION.search(comment)
        type_name = annotation.group(1).lower() if annotation else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {type_name!r} for {key}")
        entries[key] = EnvEntry(
            key=key,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=line_number,
            default=value,
        )
    return entries


def load_env_example(path: str | Path) -> dict[str, EnvEntry]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT.match(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOLS
    if type_name == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    spec: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against the parsed ``spec``.

    Reports required spec keys absent from ``candidate`` (:data:`MISSING`),
    candidate keys the spec does not document (:data:`EXTRA`) and values that do
    not match the declared type (:data:`TYPE_MISMATCH`).

    Raises:
        TypeError: When a candidate value is not a string.
    """
    findings: list[EnvFinding] = []
    for key, value in candidate.items():
        if not isinstance(value, str):
            raise TypeError(f"value of {key} must be a string, got {type(value).__name__}")
        entry = spec.get(key)
        shown = mask_value(key, value, entry)
        if entry is None:
            findings.append(EnvFinding(EXTRA, key, f"{key}={shown} is not documented in .env.example"))
        elif not _matches_type(entry.type, value):
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key}={shown} is not a valid {entry.type}")
            )
    for key, entry in spec.items():
        if entry.required and key not in candidate:
            findings.append(EnvFinding(MISSING, key, f"{key} is required but not set"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
