"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text into :class:`Spec` entries
(supporting comments, quoted values and inline ``# type: int|bool|url|secret``
annotations).  ``check_env`` validates a candidate mapping and returns
sorted :class:`Issue` objects whose messages never contain raw values of
secret-annotated or sensitive-named keys.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

__all__ = [
    "MASK",
    "Issue",
    "Spec",
    "check_env",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class Spec:
    name: str
    type: str = "str"
    default: str = ""
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Issue:
    kind: str  # missing | extra | type
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_RE.search(name))


def mask_value(value: str) -> str:
    """Return a fixed mask that reveals nothing about ``value``."""
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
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
                return "".join(out), rest[i + 1 :]
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    if rest.startswith("#"):
        return "", rest
    return rest, ""


def parse_env_example(text: str) -> dict[str, Spec]:
    """Parse ``.env.example`` text; later duplicates override earlier ones."""
    specs: dict[str, Spec] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        value, comment = _split_value(m.group(2))
        tm = _TYPE_RE.search(comment)
        typ = tm.group(1).lower() if tm else "str"
        if typ not in TYPES:
            typ = "str"
        specs[name] = Spec(
            name=name,
            type=typ,
            default=value,
            required="optional" not in comment.lower(),
        )
    return specs


def _valid(typ: str, value: str) -> bool:
    v = value.strip()
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", v) is not None
    if typ == "bool":
        return v.lower() in _BOOLS
    if typ == "url":
        try:
            p = urlparse(v)
        except ValueError:
            return False
        return bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", v)
    if typ == "secret":
        return v != ""
    return True


def check_env(specs: dict[str, Spec], env: dict[str, str]) -> list[Issue]:
    """Compare ``env`` against ``specs``; issues are sorted by (kind, name)."""
    issues: list[Issue] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                issues.append(Issue("missing", name, f"missing required key {name}"))
            continue
        value = str(env[name])
        if value == "" and not spec.required:
            continue
        if not _valid(spec.type, value):
            shown = MASK if spec.sensitive else repr(value)
            issues.append(
                Issue("type", name, f"{name} expected {spec.type}, got {shown}")
            )
    for name in sorted(env):
        if name not in specs:
            issues.append(Issue("extra", name, f"undocumented key {name}"))
    order = {"missing": 0, "extra": 1, "type": 2}
    return sorted(issues, key=lambda i: (order[i.kind], i.name))


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    lines = [f"env contract: {len(issues)} issue(s)"]
    lines += [f"  [{i.kind}] {i.message}" for i in issues]
    return "\n".join(lines)
