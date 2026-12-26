"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvDiagnostic`:

- ``missing``: a required key the candidate does not define;
- ``extra``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped in
single or double quotes, in which case ``#`` inside the quotes is literal; an
unquoted value ends at the first ``#`` preceded by whitespace.  The trailing
comment may carry annotations::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    DATABASE_URL=        # type: url
    API_TOKEN=''         # type: secret

``type:`` is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
``secret`` (any non-blank string); the word ``optional`` marks a key that may
be absent, and the word ``secret`` marks a key of another type as secret, as in
``# type: int, secret``.  Unknown types, malformed lines and duplicate keys
raise :class:`ValueError` naming the line number.

Masking
-------
Diagnostics never contain a raw value of a ``secret``-annotated key or of a key
whose name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY`` ...): such
values are rendered as :data:`MASK`.  Values of undocumented keys are never
rendered at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "****"

VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SECRET_RE = re.compile(r"\bsecret\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|DSN",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0
    secret: bool = False

    @property
    def sensitive(self) -> bool:
        return self.secret or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(spec: Optional[EnvVarSpec], name: str, value: str) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if it is sensitive."""
    if (spec is not None and spec.sensitive) or is_sensitive_name(name):
        return MASK
    return repr(value)


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return raw[1:end], rest[1:]
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            default=value,
            line=lineno,
            secret=var_type == "secret" or bool(_SECRET_RE.search(comment)),
        )
    return specs


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value.strip())
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs`` and return sorted diagnostics."""
    diagnostics: List[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string")
        if not _matches_type(spec.type, value):
            shown = mask_value(spec, name, value)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch", name, f"expected {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                EnvDiagnostic("extra", name, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _KIND_ORDER[d.kind]))
    return diagnostics


def format_diagnostics(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; an empty list renders as ``OK``."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(d) for d in diagnostics)
