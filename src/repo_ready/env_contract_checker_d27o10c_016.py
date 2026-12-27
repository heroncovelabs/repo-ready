"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``
or disk.  :func:`parse_env_example` turns ``.env.example`` text into
:class:`EnvSpec` entries and :func:`check_env_contract` compares a candidate
mapping with them, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped
in single or double quotes, in which case ``#`` inside them is literal text;
an unquoted value ends at the first ``#`` that starts it or follows whitespace
(so ``KEY=  # type: secret`` documents an empty example value).  The inline
comment after the value may carry annotations::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    API_URL=https://x.io # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url`` and ``secret``; keys without a
type annotation accept any string.  Every documented key is required unless
its inline comment contains the word ``optional``.  Malformed lines, invalid
key names, unknown types and duplicate keys raise :class:`ValueError` whose
message cites the line number but never the line's content.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name contains
a sensitive token (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...).
Sensitive values are replaced by :data:`MASK` in every finding message and are
excluded from the ``repr`` of :class:`EnvSpec`, so raw values never appear in
diagnostic output.  Values of undocumented keys are never reported at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})
SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str | None = None
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class EnvFinding:
    """One contract violation; ``message`` is safe to print."""

    key: str
    kind: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive ``_``-separated token."""
    upper = name.upper()
    tokens = upper.split("_")
    return any(token in SENSITIVE_TOKENS for token in tokens) or upper.endswith(
        ("KEY", "TOKEN", "SECRET", "PASSWORD")
    )


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: invalid key name")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        example, comment = _split_value(rest.strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {name}")
        specs[name] = EnvSpec(
            name=name,
            type=value_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            example=example,
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        trailing = rest[end + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], trailing[1:]
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _type_error(value_type: str | None, value: str) -> str | None:
    """Return why ``value`` does not match ``value_type``, or ``None``."""
    if value_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not (parts.scheme and parts.netloc):
            return "expected a URL with scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``env`` with ``specs`` and return sorted findings."""
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding(name, "missing", f"{name}: required key is missing")
                )
            continue
        value = env[name]
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                EnvFinding(
                    name,
                    "type_mismatch",
                    f"{name}: {reason} (type: {spec.type}), got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding(name, "extra", f"{name}: key is not documented in .env.example")
            )
    return sorted(findings)


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one line each, or ``OK`` when there are none."""
    if not findings:
        return "OK: environment matches .env.example"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
