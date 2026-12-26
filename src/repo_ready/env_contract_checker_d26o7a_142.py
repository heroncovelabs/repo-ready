"""Check runtime environment mappings against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract`` mapping each documented key to an ``EnvSpec``:

- blank lines and ``#`` comment lines are ignored; a trailing ``# ...``
  comment after an unquoted value is ignored too;
- ``export KEY=value``, single-quoted (literal) and double-quoted (backslash
  escapes for ``"`` and ``\\``) values are supported;
- an inline ``# type: int|bool|url|secret`` annotation sets the expected type.
  Keys without an annotation are untyped strings;
- a key whose example value is empty is *required*; a key with a non-empty
  example value is optional.

``check_env(contract, candidate)`` compares a candidate mapping against the
contract and reports missing required keys, extra undocumented keys and type
mismatches. Findings are sorted by key and kind, so output is deterministic.

Masking: a value is sensitive when its key name looks secret (``PASSWORD``,
``API_KEY``, ``TOKEN``, ...) or its contract type is ``secret``. Sensitive
values are never rendered; every other value is shown with URL credentials
removed. Parse errors carry line numbers and key names only, never values.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContract",
    "EnvContractError",
    "EnvFinding",
    "EnvReport",
    "EnvSpec",
    "check_env",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
]

MASK = "***"

VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

KIND_MISSING = "missing_required"
KIND_EXTRA = "extra_undocumented"
KIND_TYPE = "type_mismatch"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\b", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(//)[^/@\s]*@")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"^[+-]?[0-9]+$")


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed. Messages never include values."""


@dataclass(frozen=True)
class EnvSpec:
    key: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContract:
    specs: Mapping[str, EnvSpec] = field(default_factory=dict)

    def __contains__(self, key: object) -> bool:
        return key in self.specs


@dataclass(frozen=True)
class EnvFinding:
    kind: str
    key: str
    message: str
    sensitive: bool = False


@dataclass(frozen=True)
class EnvReport:
    findings: tuple[EnvFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} finding(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, type_: str | None = None) -> str:
    """Return the display form of ``value``: ``MASK`` if sensitive, else with URL credentials removed."""
    if type_ == "secret" or is_sensitive_key(key):
        return MASK
    return _URL_USERINFO_RE.sub(r"\1" + MASK + "@", value)


def _unquote_and_strip(raw: str, line_no: int, key: str) -> tuple[str, str]:
    """Return ``(value, trailing_comment)`` for the raw text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        out: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw) and raw[i + 1] in ('"', "\\"):
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise EnvContractError(f"line {line_no}: unexpected text after quoted value of {key}")
                return "".join(out), rest
            out.append(ch)
            i += 1
        raise EnvContractError(f"line {line_no}: unterminated quoted value for {key}")
    m = re.search(r"(^|\s)#", raw)
    if m:
        return raw[: m.start()].rstrip(), raw[m.start() :].strip()
    return raw, ""


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``.

    Raises ``EnvContractError`` (with line number and key, never a value) on malformed
    lines, duplicate keys, or unknown ``# type:`` annotations.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        if "=" not in body:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        key, _, raw_value = body.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {line_no}: invalid key name")
        if key in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {key} (first at line {specs[key].line})")
        value, comment = _unquote_and_strip(raw_value, line_no, key)
        type_: str | None = None
        ann = _TYPE_ANNOTATION_RE.search(comment) if comment else None
        if ann:
            type_ = ann.group(1).lower()
            if type_ not in VALID_TYPES:
                raise EnvContractError(f"line {line_no}: unknown type annotation for {key}")
        specs[key] = EnvSpec(key=key, type=type_, required=value == "", line=line_no)
    return EnvContract(specs=dict(specs))


def _type_error(type_: str, value: str) -> str | None:
    if type_ == "int":
        return None if _INT_RE.match(value.strip()) else "expected int"
    if type_ == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "expected bool"
    if type_ == "url":
        parts = urlsplit(value.strip())
        return None if parts.scheme and parts.netloc else "expected url with scheme and host"
    return None  # secret: any non-empty value is accepted


def check_env(contract: EnvContract, candidate: Mapping[str, str]) -> EnvReport:
    """Compare ``candidate`` with ``contract``; never includes sensitive values in findings."""
    findings: list[EnvFinding] = []
    for key, spec in contract.specs.items():
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                findings.append(EnvFinding(KIND_MISSING, key, "required key is missing or empty", spec.sensitive))
            continue
        if spec.type is None or spec.type == "secret":
            continue
        problem = _type_error(spec.type, value)
        if problem:
            shown = mask_value(key, value, spec.type)
            findings.append(EnvFinding(KIND_TYPE, key, f"{problem} (got {shown!r})", spec.sensitive))
    for key in candidate:
        if key not in contract.specs:
            findings.append(
                EnvFinding(KIND_EXTRA, key, "key is not documented in .env.example", is_sensitive_key(key))
            )
    findings.sort(key=lambda f: (f.key, f.kind))
    return EnvReport(findings=tuple(findings))
