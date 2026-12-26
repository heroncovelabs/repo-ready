"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text (comments, blank lines,
``export`` prefixes, quoted values and inline ``# type: int|bool|url|secret``
annotations).  ``check_environment`` validates a candidate mapping against the
parsed contract and reports missing required keys, extra undocumented keys and
type mismatches.  Values of secret-annotated or sensitive-named keys are never
printed: every diagnostic goes through :func:`mask_value`.  Standard library
only; output is sorted so identical input yields identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "ContractReport",
    "EnvSpec",
    "Issue",
    "check_environment",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_ANN = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_INT = re.compile(r"[+-]?\d+\Z")


def is_sensitive_name(name: str) -> bool:
    """Return True when the key name suggests a secret."""
    return bool(_SENSITIVE.search(name))


def mask_value(value: object) -> str:
    """Return a fixed mask that reveals nothing about the value."""
    return MASK


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str = "str"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


@dataclass
class ContractReport:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def of_kind(self, kind: str) -> list[Issue]:
        return [i for i in self.issues if i.kind == kind]

    def format(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.issues)} issue(s)"]
        lines += [f"- [{i.kind}] {i.key}: {i.message}" for i in self.issues]
        return "\n".join(lines)


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        i = 1
        out = []
        while i < len(rest):
            c = rest[i]
            if c == "\\" and quote == '"' and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == quote:
                tail = rest[i + 1 :].strip()
                return "".join(out), tail if tail.startswith("#") else ""
            out.append(c)
            i += 1
        return "".join(out), ""  # unterminated: take the remainder
    if rest.startswith("#"):
        return "", rest
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a name -> :class:`EnvSpec` mapping.

    Keys are required unless the trailing comment contains ``optional``.
    Unknown types and malformed lines raise ValueError.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, rest = line.split("=", 1)
        name = name.strip()
        if not _KEY.match(name):
            raise ValueError(f"line {lineno}: invalid key name {name!r}")
        value, comment = _split_value(rest)
        typ = "str"
        m = _TYPE_ANN.search(comment)
        if m:
            typ = m.group(1).lower()
            if typ not in SUPPORTED_TYPES:
                raise ValueError(f"line {lineno}: unsupported type {typ!r}")
        optional = bool(re.search(r"\boptional\b", comment, re.I))
        specs[name] = EnvSpec(name, typ, not optional, value, lineno)
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    t = spec.type
    if t == "int":
        return None if _INT.match(value.strip()) else "expected int"
    if t == "bool":
        return None if value.strip().lower() in _BOOLS else "expected bool"
    if t == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected url"
        return None if parts.scheme and parts.netloc else "expected url"
    if t == "secret":
        return None if value else "expected non-empty secret"
    return None


def check_environment(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``specs``; issues are sorted by kind then key."""
    issues: list[Issue] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                issues.append(Issue("missing", name, "required key is not set"))
            continue
        value = str(env[name])
        err = _type_error(spec, value)
        if err:
            shown = mask_value(value) if spec.sensitive else repr(value)
            issues.append(Issue("type", name, f"{err}, got {shown}"))
    for name in sorted(k for k in env if k not in specs):
        if is_sensitive_name(name):
            shown = mask_value(env[name])
        else:
            shown = repr(str(env[name]))
        issues.append(Issue("extra", name, f"undocumented key (value {shown})"))
    order = {"missing": 0, "extra": 1, "type": 2}
    issues.sort(key=lambda i: (order[i.kind], i.key))
    return ContractReport(issues)
