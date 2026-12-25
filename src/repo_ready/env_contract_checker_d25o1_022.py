"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` document.  Each ``KEY=value``
line declares a variable; an inline ``# type: int|bool|url|secret`` comment
(or a ``# type: ...`` comment on the preceding line) annotates its type.
Variables without an annotation are plain strings.  Every documented key is
required unless annotated ``# optional``.

``check_environment`` validates a candidate mapping and returns a
:class:`Report`.  Every secret-annotated or sensitive-named value is masked in
all diagnostics, so raw values never appear.  Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlparse

__all__ = [
    "EnvSpec",
    "Issue",
    "MASK",
    "Report",
    "SENSITIVE_NAME_RE",
    "TYPES",
    "check_environment",
    "check_text",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_OPTIONAL_RE = re.compile(r"#.*\boptional\b", re.I)
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    type: str = "str"
    required: bool = True
    example: str = ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or bool(SENSITIVE_NAME_RE.search(self.key))


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def of_kind(self, kind: str) -> list[Issue]:
        return [i for i in self.issues if i.kind == kind]

    def format(self) -> str:
        if self.ok:
            return "environment contract: OK"
        lines = [f"environment contract: {len(self.issues)} issue(s)"]
        lines.extend(f"  {i}" for i in self.issues)
        return "\n".join(lines)


def mask_value(value: object) -> str:
    """Return a fixed mask that reveals nothing about ``value``."""
    return MASK


def _split_comment(raw: str) -> tuple[str, str]:
    """Split ``raw`` into (value text, trailing comment), honoring quotes."""
    s = raw.strip()
    if s[:1] in ("'", '"'):
        q = s[0]
        i = 1
        out: list[str] = []
        while i < len(s):
            c = s[i]
            if q == '"' and c == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                out.append(_ESCAPES.get(nxt, c + nxt))
                i += 2
                continue
            if c == q:
                return "".join(out), s[i + 1 :].strip()
            out.append(c)
            i += 1
        return s[1:], ""  # unterminated quote: take the rest literally
    m = re.search(r"(^|\s)#", s)
    if m:
        return s[: m.start()].strip(), s[m.start() :].strip()
    return s, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{key: EnvSpec}`` (file order)."""
    specs: dict[str, EnvSpec] = {}
    pending_type: str | None = None
    pending_optional = False
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            pending_type, pending_optional = None, False
            continue
        if stripped.startswith("#"):
            m = _TYPE_RE.match(stripped)
            if m:
                pending_type = m.group(1).lower()
            if _OPTIONAL_RE.match(stripped):
                pending_optional = True
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        key, sep, rest = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid entry")
        value, comment = _split_comment(rest)
        m = _TYPE_RE.search(comment)
        typ = m.group(1).lower() if m else (pending_type or "str")
        if typ not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {typ!r} for {key}")
        optional = pending_optional or bool(_OPTIONAL_RE.search(comment))
        specs[key] = EnvSpec(key, typ, not optional, value)
        pending_type, pending_optional = None, False
    return specs


def _type_error(typ: str, value: str) -> str | None:
    v = value.strip()
    if typ == "int":
        return None if _INT_RE.match(v) else "expected an integer"
    if typ == "bool":
        return None if v.lower() in _BOOLS else "expected a boolean"
    if typ == "url":
        p = urlparse(v)
        ok = bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", v)
        return None if ok else "expected a URL"
    if typ == "secret":
        return None if v else "expected a non-empty secret"
    return None


def check_environment(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> Report:
    """Validate ``env`` against ``specs``; diagnostics never contain secrets."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            if spec.required:
                issues.append(Issue("missing", key, "required key is not set"))
            continue
        value = str(env[key])
        err = _type_error(spec.type, value)
        if err:
            shown = MASK if spec.sensitive else repr(value)
            issues.append(Issue("type", key, f"{err} ({spec.type}), got {shown}"))
    for key in sorted(k for k in env if k not in specs):
        shown = MASK if SENSITIVE_NAME_RE.search(key) else "<undocumented>"
        issues.append(Issue("extra", key, f"undocumented key (value {shown})"))
    return Report(issues)


def check_text(example_text: str, env: Mapping[str, str]) -> Report:
    """Parse ``example_text`` and check ``env`` against it."""
    return check_environment(parse_env_example(example_text), env)
