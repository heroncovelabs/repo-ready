"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`Diagnostic`:

- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double quoted"`` (``\\"`` and ``\\\\`` escapes) or ``'single quoted'``
(literal); a ``#`` inside quotes is part of the value.  A bare value ends at
the first ``#`` that starts it or is preceded by whitespace, so ``KEY=#x`` is
an empty value with a comment; quote it to keep the ``#``.  The trailing
comment may carry annotations::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    DATABASE_URL="postgres://localhost/app"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, invalid key names, unterminated quotes and
unknown types raise :class:`ValueError` naming the line number.

Masking
-------
Values of keys annotated ``secret`` or with a sensitive-looking name
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) are replaced by :data:`MASK` in
every diagnostic, whether or not the key is documented.  Credentials embedded
in the userinfo part of a URL are masked as well.  Raw sensitive values never
enter a :class:`Diagnostic`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "******"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)
_SENSITIVE_FRAGMENTS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD")
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` never contains a raw sensitive value."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    tokens = [token for token in re.split(r"[^A-Z0-9]+", name.upper()) if token]
    return any(
        token in _SENSITIVE_TOKENS
        or any(fragment in token for fragment in _SENSITIVE_FRAGMENTS)
        for token in tokens
    )


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    A key assigned more than once keeps its last assignment.
    """
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY_RE.match(key):
            raise ValueError(f"line {line_no}: invalid key name {key!r}")
        value, comment = _split_value(rest.strip(), line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            example=value,
            line=line_no,
        )
    return specs


def _split_value(rest: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        chars: List[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def check_env_contract(
    contract: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``contract``; diagnostics sorted by key and code."""
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
    diagnostics: List[Diagnostic] = []
    for key, spec in contract.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", key, f"{key} is required but not set")
                )
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            shown = _display_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    key,
                    f"{key} expected {spec.type}, got {shown}",
                )
            )
    for key in env:
        if key not in contract:
            diagnostics.append(
                Diagnostic("extra", key, f"{key} is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return diagnostics


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line, or a success line when there are none."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        return _is_url(value.strip())
    return True


def _is_url(value: str) -> bool:
    if not value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_SCHEME_RE.match(parts.scheme)) and bool(parts.netloc)


def _display_value(value: str, sensitive: bool) -> str:
    if sensitive:
        return MASK
    return repr(_mask_userinfo(value))


def _mask_userinfo(value: str) -> str:
    """Mask the ``user:password@`` part of anything that looks like a URL."""
    marker = value.find("://")
    if marker == -1:
        return value
    scheme_end = marker + 3
    at = value.find("@", scheme_end)
    slash = value.find("/", scheme_end)
    if at == -1 or (slash != -1 and slash < at):
        return value
    return value[:scheme_end] + MASK + value[at:]
