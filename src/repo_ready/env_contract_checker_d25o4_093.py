"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvEntry`
declarations.  Each non-blank, non-comment line is ``KEY=VALUE`` (an optional
``export`` prefix is allowed).  Values may be bare or wrapped in single or
double quotes; inside quotes ``#`` is literal, and double quotes understand
``\\"`` and ``\\\\`` escapes.  A trailing comment (``#`` preceded by
whitespace, or starting the value) may carry annotations:

- ``type: int|bool|url|secret|str`` sets the expected type (default ``str``);
- ``optional`` marks the key as not required.

:func:`check_env_contract` validates a candidate mapping and returns an
:class:`EnvContractReport` whose issues are sorted by kind (:data:`KINDS`
order) and key, so output never depends on input order.  Kinds are
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value that does not match its type).

Values of ``secret``-typed keys and of keys with sensitive names (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic;
other values are shown with :func:`repr`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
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
    "EnvEntry",
    "EnvIssue",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Issue kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: frozenset[str] = frozenset({"str", "int", "bool", "url", "secret"})
#: Fixed-width placeholder, so masked output does not reveal the value length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_DOUBLE_QUOTED = re.compile(r'"(?P<body>(?:[^"\\]|\\.)*)"')
_SINGLE_QUOTED = re.compile(r"'(?P<body>[^']*)'")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|PRIVATE|AUTH|API_?KEY|(?:^|_)KEY$",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in ``.env.example``.

    ``default`` is the example value; it is kept out of ``repr`` so it never
    leaks into logs.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvIssue:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def format(self) -> str:
        """Return one ``kind: message`` line per issue, or ``OK``."""
        if self.ok:
            return "OK"
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return bool(_SENSITIVE_NAME.search(key))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` for display: :data:`MASK` when sensitive, else its ``repr``."""
    return MASK if sensitive else repr(value)


def _split_value(rest: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    for pattern in (_DOUBLE_QUOTED, _SINGLE_QUOTED):
        match = pattern.match(rest)
        if match is None:
            continue
        body = match.group("body")
        if pattern is _DOUBLE_QUOTED:
            body = re.sub(r"\\(.)", r"\1", body)
        tail = rest[match.end():]
        if tail.strip() and not re.match(r"\s+#|#", tail):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return body, tail.strip().lstrip("#")
    if rest[:1] in ("'", '"'):
        raise ValueError(f"line {line_number}: unterminated quoted value")
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s+#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end():]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote, or an unknown ``type:`` annotation.  Messages
            name the line number but never echo its value.
    """
    entries: dict[str, EnvEntry] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        key = match.group("key")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest"), line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group("type").lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            type=value_type,
            required=_OPTIONAL_ANNOTATION.search(comment) is None,
            line=line_number,
            default=value,
        )
    return entries


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "is not a valid int"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "is not a valid bool (true/false/1/0/yes/no/on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "is not a valid url (needs scheme and host)"
    if value_type == "secret" and not value:
        return "must not be empty"
    return None


def check_env_contract(
    contract: Mapping[str, EnvEntry] | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: Entries from :func:`parse_env_example`, or ``.env.example``
            text to parse.
        candidate: The runtime environment mapping to check.

    An optional key that is present but empty is treated as unset and is not
    type-checked.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    issues: list[EnvIssue] = []
    for key, entry in entries.items():
        if key not in candidate:
            if entry.required:
                issues.append(EnvIssue(MISSING, key, f"required key {key} is not set"))
            continue
        value = candidate[key]
        if not value and not entry.required:
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = mask_value(value, entry.sensitive)
            issues.append(
                EnvIssue(TYPE_MISMATCH, key, f"{key}={shown} {reason} (expected {entry.type})")
            )
    for key in candidate:
        if key not in entries:
            issues.append(EnvIssue(EXTRA, key, f"key {key} is not documented in .env.example"))
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return EnvContractReport(tuple(issues))
