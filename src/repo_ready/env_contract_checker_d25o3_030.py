"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` turns ``.env.example`` text into an ordered mapping
of :class:`EnvVarSpec`.  The supported syntax is:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` and ``export KEY=value`` assignments, where ``KEY`` matches
  ``[A-Za-z_][A-Za-z0-9_]*``;
- unquoted values end at the first ``#`` preceded by whitespace and are
  stripped; ``"double"`` quoted values understand ``\\"``, ``\\\\``, ``\\n``
  and ``\\t`` escapes, ``'single'`` quoted values are literal;
- an inline comment may carry a type annotation, ``# type: int``, with one of
  ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``, optionally
  followed by ``optional`` (``# type: url, optional``).  Every key is required
  unless annotated optional.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number only, never the line content.

:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) and returns an :class:`EnvContractReport` whose findings are
sorted by kind (``missing``, ``extra``, ``type_mismatch``) and then key.

Values of ``secret``-annotated keys and of keys with a sensitive name (one
containing a ``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ``CREDENTIAL``,
... component) are replaced by :data:`MASK` in every diagnostic, and URL
passwords are masked in all other values, so raw secrets never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "****"
TYPES = frozenset({"str", "int", "bool", "url", "secret"})
BOOL_LITERALS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_ASSIGN_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"^type\s*:\s*([A-Za-z]+)\s*(?:,?\s*(optional))?\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``default`` is kept out of ``repr``."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation with an already-masked ``message``."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when any ``_``-separated component of ``name`` looks secret."""
    return any(part in SENSITIVE_PARTS for part in name.upper().split("_"))


def mask_value(spec_or_name: EnvVarSpec | str, value: str) -> str:
    """Return ``value`` safe for display under the given key."""
    if isinstance(spec_or_name, EnvVarSpec):
        name, secret = spec_or_name.name, spec_or_name.type == "secret"
    else:
        name, secret = spec_or_name, False
    if secret or is_sensitive_name(name):
        return MASK
    return _mask_url_password(value)


def _mask_url_password(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.password is None:
        return value
    userinfo, _, host = parts.netloc.rpartition("@")
    user = userinfo.split(":", 1)[0]
    return parts._replace(netloc=f"{user}:{MASK}@{host}").geturl()


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw[:1] in ("'", '"'):
        quote, chars, i = raw[0], [], 1
        while i < len(raw) and raw[i] != quote:
            if quote == '"' and raw[i] == "\\" and i + 1 < len(raw):
                i += 1
                chars.append(_ESCAPES.get(raw[i], "\\" + raw[i]))
            else:
                chars.append(raw[i])
            i += 1
        if i >= len(raw):
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        name = match.group(1)
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(match.group(2), lineno)
        var_type, required = "str", True
        annotation = _TYPE_RE.match(comment)
        if annotation is not None:
            var_type = annotation.group(1).lower()
            if var_type not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
            required = annotation.group(2) is None
        specs[name] = EnvVarSpec(name, var_type, required, value, lineno)
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return why ``value`` does not fit ``var_type``, or ``None`` if it does."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in BOOL_LITERALS:
        return "expected bool (" + "/".join(sorted(BOOL_LITERALS)) + ")"
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec] | str,
    env: Mapping[str, str],
    *,
    report_extra: bool = True,
) -> EnvContractReport:
    """Validate ``env`` against ``specs`` (or raw ``.env.example`` text).

    ``report_extra=False`` skips undocumented keys, which is useful when
    ``env`` is the whole process environment.
    """
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required ({spec.type}) but not set")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be str, not {type(value).__name__}")
        problem = _type_error(spec.type, value)
        if problem is not None:
            shown = mask_value(spec, value)
            findings.append(
                EnvFinding("type_mismatch", name, f"{name}: {problem}, got {shown!r}")
            )
    if report_extra:
        for name in env:
            if name not in specs:
                findings.append(
                    EnvFinding("extra", name, f"{name}: set but not documented in .env.example")
                )
    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.key))
    return EnvContractReport(tuple(findings))
