"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`;
:func:`format_findings` renders them as text.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  are made of letters, digits and underscores and must not start with a digit.
- A value may be wrapped in single or double quotes; inside quotes ``#`` is
  literal text.  An unquoted value ends at the first ``#`` that opens the
  value or follows whitespace, which starts an inline comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``int``, ``bool``, ``url`` or ``secret``.  The word
  ``optional`` anywhere in the inline comment marks the key as not required;
  every other documented key is required.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Findings
--------
- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.  ``int`` is an
  optionally signed decimal integer, ``bool`` is one of ``true``/``false``,
  ``1``/``0``, ``yes``/``no``, ``on``/``off`` (case-insensitive), ``url`` needs
  a scheme and a host, and ``secret`` accepts any non-empty value.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced with :data:`MASK` in every finding
message.  ``extra`` findings never include the value at all, and
:class:`EnvVarSpec` keeps its example value out of ``repr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "***"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|"
    r"API_?KEY|ACCESS_?KEY|AUTH|COOKIE|SESSION|SALT|DSN"
)
_FINDING_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    example: str = field(repr=False)
    type: Optional[str] = None
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name.upper()))


def mask_value(value: str, sensitive: bool) -> str:
    """Return a printable form of ``value``, or :data:`MASK` if sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        value, rest = raw[1:end], raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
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
        name, sep, raw = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            example=value,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    return value != ""


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``candidate`` against ``specs``; findings sorted by key, kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if spec.type is not None and not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch", name, f"expected {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvFinding("extra", name, "key is not documented in .env.example")
            )
    findings.sort(key=lambda f: (f.key, _FINDING_ORDER[f.kind]))
    return findings


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings one per line; an empty list renders as ``ok``."""
    if not findings:
        return "ok"
    return "\n".join(str(finding) for finding in findings)
