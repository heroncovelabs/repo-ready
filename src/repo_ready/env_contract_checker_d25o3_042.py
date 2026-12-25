"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys are
  shell-style names (letters, digits, ``_``; not starting with a digit).
- A value may be double-quoted (backslash escapes honoured), single-quoted
  (taken literally) or bare.  A ``#`` after a quoted value, or at the start
  of or after whitespace in a bare value, starts an inline comment; quote a
  value that must begin with ``#``.
- An inline comment may carry a type annotation ``# type: int``, ``bool``,
  ``url`` or ``secret``.  Unannotated keys are plain strings.
- A key with an empty value is required; a key with an example value is
  optional (the value documents its default).

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming only the line number, never the line content.

Diagnostics
-----------
:func:`check_env_contract` returns an :class:`EnvContractReport` whose issues
are ``missing`` (a required key is absent), ``extra`` (a key the contract does
not document) and ``type_mismatch`` (a value that does not parse as its
annotated type).  Messages never contain a raw value of a ``secret``-annotated
or sensitive-named key: such values are replaced by :data:`MASK`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvIssue",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Issue kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value.  Fixed-width, so it does
#: not leak the length of the value either.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:SECRET|PASSWORD|PASSWD|PASS|PWD|TOKEN|CREDENTIALS?|AUTH|SALT|"
    r"PRIVATE|APIKEY|API_KEY|ACCESS_KEY|SIGNING_KEY|ENCRYPTION_KEY|SESSION_KEY|DSN)(?:_|$)"
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "$": "$"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example ``default``, value ``type`` and whether it is ``required``."""

    name: str
    default: str
    type: str
    required: bool

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)

    def __repr__(self) -> str:
        default = MASK if self.sensitive and self.default else self.default
        return (
            f"EnvVarSpec(name={self.name!r}, default={default!r}, "
            f"type={self.type!r}, required={self.required!r})"
        )


@dataclass(frozen=True)
class EnvIssue:
    """One diagnostic.  ``message`` is already masked; no raw value is stored."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_kind(self, kind: str) -> tuple[EnvIssue, ...]:
        return tuple(issue for issue in self.issues if issue.kind == kind)

    def format(self) -> str:
        """Return one ``kind: message`` line per issue, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return _SENSITIVE_NAME.search(name.upper()) is not None


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` as safe to display: :data:`MASK` for sensitive keys, else unchanged."""
    if (spec is not None and spec.sensitive) or is_sensitive_name(name):
        return MASK
    return value


def _parse_double_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for ``rest`` starting with ``"``."""
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest.startswith('"'):
        value, remainder = _parse_double_quoted(rest, lineno)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, remainder = rest[1:close], rest[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, remainder[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: For a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown type annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        entry = _ENTRY.fullmatch(line)
        if entry is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        key = entry.group("key")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key name")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(entry.group("rest"), lineno)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group("type").lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {key!r}")
        specs[key] = EnvVarSpec(key, value, value_type, required=value == "")
    return specs


def _type_error(value: str, value_type: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if value_type == "secret" and value == "":
        return "expected a non-empty secret"
    return None


def check_env_contract(
    contract: Mapping[str, EnvVarSpec] | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` (e.g. ``dict(os.environ)``) against ``contract``.

    Args:
        contract: Specs from :func:`parse_env_example`, or ``.env.example``
            text to parse.
        candidate: The runtime key/value mapping to check.

    Returns:
        An :class:`EnvContractReport` with issues sorted by kind (in
        :data:`KINDS` order) then key.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    issues: list[EnvIssue] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                issues.append(EnvIssue(MISSING, name, f"{name} is required but not set"))
            continue
        value = candidate[name]
        reason = _type_error(value, spec.type)
        if reason is not None:
            shown = mask_value(name, value, spec)
            issues.append(
                EnvIssue(TYPE_MISMATCH, name, f"{name} has invalid {spec.type} value {shown!r}: {reason}")
            )
    for name in candidate:
        if name not in specs:
            issues.append(EnvIssue(EXTRA, name, f"{name} is set but not documented in .env.example"))
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return EnvContractReport(tuple(issues))
