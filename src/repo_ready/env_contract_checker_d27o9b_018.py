"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.  Values may be unquoted, ``"double"`` quoted
  (``\\"`` and ``\\\\`` escapes) or ``'single'`` quoted (literal).
- An inline comment starts with ``#`` after whitespace (or right after a
  closing quote).  It may carry ``type: int|bool|url|secret|str`` (default
  ``str``) and the word ``optional``, e.g. ``PORT=8080  # type: int, optional``.
- Every documented key is required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, so example values never leak into errors.

Validation
----------
- ``missing``: a required key that is absent or empty;
- ``type_mismatch``: a non-empty value that does not satisfy its type
  (``int``: optional sign and digits; ``bool``: ``true/false/1/0/yes/no/on/off``
  in any case; ``url``: a scheme and a network location; ``secret`` and
  ``str``: any value);
- ``undocumented``: a key in the mapping that the contract does not declare.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
looks sensitive (see :func:`is_sensitive_name`).  Diagnostics only ever quote a
value for type mismatches and replace sensitive values with :data:`MASK`;
missing and undocumented keys are reported by name alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")
KINDS = ("missing", "type_mismatch", "undocumented")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_SUBSTRINGS = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|APIKEY|CREDENTIAL|PRIVATE"
)
_SENSITIVE_PARTS = re.compile(r"(?:^|_)(?:KEY|PWD|AUTH|PIN|SALT|DSN)(?:_|$)")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key; ``default`` is kept out of ``repr`` to avoid leaks."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractIssue:
    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    issues: tuple[ContractIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_kind(self, kind: str) -> tuple[ContractIssue, ...]:
        return tuple(issue for issue in self.issues if issue.kind == kind)

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive_name(name: str) -> bool:
    """Return whether a key name suggests its value is a credential."""
    upper = name.upper()
    return bool(_SENSITIVE_SUBSTRINGS.search(upper) or _SENSITIVE_PARTS.search(upper))


def mask_value(name: str, value: str, *, secret: bool = False) -> str:
    """Return ``value`` quoted for diagnostics, or :data:`MASK` if sensitive."""
    if secret or is_sensitive_name(name):
        return MASK
    return repr(value)


def _parse_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, remainder)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, remainder = _parse_quoted(rest, lineno)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            default=value,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOL_WORDS
    if var_type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(_SCHEME_RE.fullmatch(parts.scheme) and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``specs``; issues are sorted by kind then key."""
    issues: list[ContractIssue] = []
    for name, spec in specs.items():
        value = env.get(name)
        if not value:
            if spec.required:
                state = "is empty" if value == "" else "is not set"
                issues.append(
                    ContractIssue("missing", name, f"required key {name} {state}")
                )
            continue
        if not _matches_type(spec.type, value):
            shown = mask_value(name, value, secret=spec.sensitive)
            issues.append(
                ContractIssue(
                    "type_mismatch",
                    name,
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            issues.append(
                ContractIssue("undocumented", name, f"undocumented key {name}")
            )
    issues.sort(key=lambda issue: (KINDS.index(issue.kind), issue.key))
    return ContractReport(tuple(issues))
