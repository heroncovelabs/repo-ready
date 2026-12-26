"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvEntry`
records.  Each non-blank, non-comment line is ``KEY=VALUE`` (an optional
leading ``export`` is allowed).  Values may be single- or double-quoted; an
unquoted value ends at the first ``#`` preceded by whitespace.  The trailing
comment may annotate the entry:

- ``# type: int|bool|url|secret`` declares the expected value type (entries
  without an annotation are plain strings);
- the word ``optional`` marks the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.

:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) and returns a :class:`ContractReport` whose diagnostics are
sorted by kind and key:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.

Diagnostics never contain raw values of secret-annotated keys or keys whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...); those are
shown as :data:`MASK`.  Credentials embedded in URL values are masked too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: Optional[str]
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: Tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    return bool(_SENSITIVE_RE.search(key))


def _split_value(raw: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return stripped[1:end], rest[1:].strip()
    value, sep, comment = raw.replace("\t", " ").partition(" #")
    return value.strip(), comment.strip() if sep else ""


def parse_env_example(text: str) -> Tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text; raise :class:`ValueError` on bad lines.

    Error messages name the line number only, never the line's contents.
    """
    entries = []
    seen = set()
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
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key}")
        entries.append(
            EnvEntry(
                key=key,
                default=value,
                type=value_type,
                required=not _OPTIONAL_RE.search(comment),
                line=line_no,
            )
        )
    return tuple(entries)


def _matches_type(value: str, value_type: Optional[str]) -> bool:
    if value_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _mask_url_credentials(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if "@" not in parts.netloc:
        return value
    host = parts.netloc.rpartition("@")[2]
    return parts._replace(netloc=f"{MASK}@{host}").geturl()


def mask_value(key: str, value: str, sensitive: bool = False) -> str:
    """Return ``value`` as it may appear in diagnostics."""
    if sensitive or is_sensitive_name(key):
        return MASK
    return _mask_url_credentials(value)


def check_env_contract(
    contract: Union[str, Tuple[EnvEntry, ...]],
    candidate: Mapping[str, str],
) -> ContractReport:
    """Validate ``candidate`` against ``contract`` (entries or example text)."""
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    documented = {entry.key: entry for entry in entries}
    diagnostics = []
    for entry in entries:
        if entry.key not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic("missing", entry.key, "required key is not set")
                )
            continue
        value = candidate[entry.key]
        if not _matches_type(value, entry.type):
            shown = mask_value(entry.key, value, entry.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    entry.key,
                    f"expected {entry.type}, got {shown!r}",
                )
            )
    for key in candidate:
        if key not in documented:
            diagnostics.append(
                Diagnostic("extra", key, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.kind, d.key))
    return ContractReport(tuple(diagnostics))
