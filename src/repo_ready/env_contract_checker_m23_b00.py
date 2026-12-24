"""Check a runtime environment against a ``.env.example`` contract.

Pure standard library and deterministic.  A ``.env.example`` file declares
keys, optionally with an inline type annotation comment (``# type: int``)
where the type is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``.
Keys without a value (``KEY=``) are required; keys with a value are optional
and the value is a documented default.  Values of secret-annotated or
sensitive-named keys are always masked in diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "***"
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+\S*$")

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"


@dataclass(frozen=True)
class Spec:
    name: str
    type: str = "str"
    required: bool = False
    default: str = ""
    sensitive: bool = False


@dataclass(frozen=True)
class Finding:
    kind: str
    key: str
    message: str


@dataclass
class Report:
    findings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        return "\n".join(f"{f.kind}: {f.key}: {f.message}" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_RE.search(name))


def mask(value) -> str:
    """Mask a value entirely; empty values stay visibly empty."""
    return MASK if value not in (None, "") else "<empty>"


def _split_value(rest: str):
    """Return (value, comment) from the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        q = rest[0]
        i = 1
        out = []
        while i < len(rest):
            c = rest[i]
            if q == '"' and c == "\\" and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == q:
                return "".join(out), rest[i + 1:]
            out.append(c)
            i += 1
        return rest[1:], ""  # unterminated: take the remainder
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start():]
    return rest, ""


def parse_env_example(text: str) -> dict:
    """Parse ``.env.example`` text into ``{name: Spec}``.

    A ``# type: X`` comment on the line (or alone on the preceding line)
    sets the type.  Unknown types raise :class:`ValueError`.
    """
    specs = {}
    pending = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            pending = None
            continue
        if line.startswith("#"):
            m = _TYPE_RE.match(line)
            if m:
                pending = m.group(1).lower()
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        value, comment = _split_value(m.group(2))
        tm = _TYPE_RE.search(comment)
        typ = tm.group(1).lower() if tm else pending
        pending = None
        if typ is None:
            typ = "str"
        if typ not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {typ!r} for {name}")
        specs[name] = Spec(
            name=name,
            type=typ,
            required=(value == ""),
            default=value,
            sensitive=(typ == "secret" or is_sensitive_name(name)),
        )
    return specs


def _type_ok(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        return _URL_RE.match(value.strip()) is not None
    return True


def check_env(specs: Mapping, env: Mapping) -> Report:
    """Validate ``env`` against ``specs``; findings are sorted and masked."""
    findings = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env or (spec.required and str(env[name]) == ""):
            if spec.required:
                findings.append(Finding(MISSING, name, "required key is not set"))
            continue
        value = str(env[name])
        if not _type_ok(spec.type, value):
            shown = mask(value) if spec.sensitive else repr(value)
            findings.append(
                Finding(TYPE_MISMATCH, name, f"expected {spec.type}, got {shown}")
            )
    for name in sorted(k for k in env if k not in specs):
        shown = mask(env[name]) if is_sensitive_name(name) else repr(str(env[name]))
        findings.append(Finding(EXTRA, name, f"undocumented key (value {shown})"))
    order = {MISSING: 0, EXTRA: 1, TYPE_MISMATCH: 2}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return Report(findings)


def check_text(example_text: str, env: Mapping) -> Report:
    return check_env(parse_env_example(example_text), env)
