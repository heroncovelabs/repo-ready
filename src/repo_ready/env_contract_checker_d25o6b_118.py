"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted findings.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"`` and ``\\\\`` escapes are honoured).  A ``#``
  inside quotes is part of the value; for unquoted values a ``#`` preceded by
  whitespace (or at the start of the value) begins an inline comment.
- An inline comment may carry a type annotation ``# type: <type>`` where
  ``<type>`` is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``.  A
  trailing ``?`` (``# type: int?``) marks the key optional; every other key
  is required.  Keys without an annotation are ``str``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, so example values never leak into errors.

Validation
----------
:func:`check_env_contract` reports three kinds of :class:`Finding`:

- ``missing``: a required key that is absent or empty;
- ``extra``: a key present in the environment but not documented;
- ``type_mismatch``: a non-empty value that does not satisfy the key's type.

Masking
-------
Values of ``secret``-annotated keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...) are rendered as
:data:`MASK` in every message.  Other values are shown with any password in a
URL's userinfo replaced by :data:`MASK`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)(\?)?")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|CREDENTIAL|PRIVATE|"
    r"API_?KEY|ACCESS_?KEY|AUTH|COOKIE|SESSION|SALT|SIGNATURE|DSN)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0


@dataclass(frozen=True)
class Finding:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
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
        value, comment = _split_value(rest.strip(), lineno)
        var_type, required = _parse_annotation(comment, lineno)
        specs[key] = EnvVarSpec(key, value, var_type, required, lineno)
    return specs


def load_env_example(path: "str | Path") -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Finding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and kind."""
    findings: List[Finding] = []
    for name, spec in specs.items():
        value = env.get(name)
        if value is None or value == "":
            if spec.required:
                findings.append(
                    Finding("missing", name, f"{name}: required key is missing")
                )
            continue
        if not _matches_type(spec.type, value):
            shown = _display(name, value, spec.type)
            findings.append(
                Finding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            shown = _display(name, env[name], None)
            findings.append(
                Finding("extra", name, f"{name}: undocumented key (value {shown})")
            )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def format_report(findings: List[Finding]) -> str:
    """Render findings one per line, or ``OK`` when there are none."""
    if not findings:
        return "OK"
    return "\n".join(str(finding) for finding in findings)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
        i = 1
        while i < len(rest):
            char = rest[i]
            if quote == '"' and char == "\\" and i + 1 < len(rest):
                chars.append(rest[i + 1])
                i += 2
                continue
            if char == quote:
                break
            chars.append(char)
            i += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[i + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _parse_annotation(comment: str, lineno: int) -> Tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str", True
    var_type = match.group(1).lower()
    if var_type not in TYPES:
        raise ValueError(f"line {lineno}: unknown type {match.group(1)!r}")
    return var_type, match.group(2) is None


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
    return True


def _display(name: str, value: str, var_type: Optional[str]) -> str:
    """Return ``value`` safe for diagnostics."""
    if var_type == "secret" or is_sensitive_name(name):
        return MASK
    return repr(_redact_url_password(value))


def _redact_url_password(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.password is None:
        return value
    userinfo, _, host = parts.netloc.rpartition("@")
    user = userinfo.partition(":")[0]
    return parts._replace(netloc=f"{user}:{MASK}@{host}").geturl()
