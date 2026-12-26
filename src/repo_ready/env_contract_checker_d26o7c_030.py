"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  ``VALUE`` may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (``\\"``, ``\\\\``
and ``\\n`` escapes are decoded).  A bare value ends at the first ``#`` that starts
it or is preceded by whitespace; a quoted value may be followed by a comment.

An inline comment may annotate the key:

- ``# type: int|bool|url|secret`` sets the value type checked at runtime;
- the word ``optional`` marks the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Every key without ``optional`` is required.  Malformed lines, unknown types and
duplicate keys raise :class:`ValueError` naming the line number, never the
line content.

Validation
----------
:func:`check_env_contract` compares a candidate mapping (typically
``os.environ``) with the contract and returns :class:`Diagnostic` records of
kind ``missing`` (a required key is absent), ``extra`` (a key the contract does
not document) or ``type_mismatch`` (a value does not match its declared type),
sorted by kind in :data:`KINDS` order and then by key.

Masking
-------
Values of ``secret``-typed keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...) are replaced with
:data:`MASK` in every diagnostic message.  Messages are additionally scrubbed
of any occurrence of such a value, so a secret reused under a harmless key name
is masked too.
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
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Value types an inline ``# type:`` annotation may declare.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value; it never reveals the length.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``type`` is one of :data:`TYPES` or ``None`` (any string).  ``example`` is
    the documented example value; it is kept out of ``repr`` because it may be
    a placeholder secret.
    """

    name: str
    type: str | None = None
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return _SENSITIVE_NAME.search(name) is not None


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                escaped = raw[index + 1]
                chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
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
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line that is not ``KEY=VALUE``, an invalid key, an
            unterminated quote, an unknown ``# type:`` or a duplicate key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(
                f"line {lineno}: unknown type {value_type!r} for {key!r}; expected one of {', '.join(TYPES)}"
            )
        specs[key] = EnvVarSpec(
            name=key,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            example=value,
        )
    return specs


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def _scrub(message: str, secrets: list[str]) -> str:
    for secret in secrets:
        message = message.replace(secret, MASK)
    return message


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``env`` against ``contract``.

    Args:
        contract: ``.env.example`` text, or specs as returned by
            :func:`parse_env_example`.
        env: The candidate runtime mapping, e.g. ``os.environ``.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order) and key.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")

    def is_sensitive_key(name: str) -> bool:
        return specs[name].sensitive if name in specs else is_sensitive_name(name)

    secrets = {spec.example for spec in specs.values() if spec.sensitive and spec.example}
    secrets.update(value for name, value in env.items() if value and is_sensitive_key(name))

    def display(name: str, value: str) -> str:
        # A value embedding a secret is masked whole: repr() escaping could
        # otherwise hide the secret from the final scrub.
        hidden = is_sensitive_key(name) or any(secret in value for secret in secrets)
        return MASK if hidden else repr(value)

    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(Diagnostic(MISSING, name, f"required key {name!r} is not set"))
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects type {spec.type} but got {display(name, value)}",
                )
            )
    for name, value in env.items():
        if name in specs:
            continue
        diagnostics.append(
            Diagnostic(
                EXTRA,
                name,
                f"key {name!r} is not documented in .env.example (value {display(name, value)})",
            )
        )

    # Longest first, so a secret containing another secret is masked whole.
    ordered_secrets = sorted(secrets, key=lambda secret: (-len(secret), secret))
    masked = [
        Diagnostic(item.kind, item.key, _scrub(item.message, ordered_secrets)) for item in diagnostics
    ]
    return sorted(masked, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines (empty string when clean)."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
