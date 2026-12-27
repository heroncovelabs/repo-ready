"""Deterministic .env.example vs runtime environment contract checker.

All diagnostics mask secret-annotated or sensitive-named values.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

TYPES = ("int", "bool", "url", "secret")
MASK = "***"
SENSITIVE_NAME = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANN = re.compile(r"#\s*type\s*:\s*(\S*)\s*$", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no"}


class EnvContractError(ValueError):
    """Raised for malformed .env.example input."""


@dataclass(frozen=True)
class EnvVar:
    name: str
    default: str
    type: str  # "str" when unannotated

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Issue:
    kind: str  # missing | extra | type_mismatch
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_NAME.search(name))


def mask(value: object) -> str:
    return MASK


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return (value, trailing comment) for the text after '='."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        end = rest.find(q, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quote")
        tail = rest[end + 1:].strip()
        if tail and not tail.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], tail
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start():].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse .env.example text into documented variables (fail-closed)."""
    result: dict[str, EnvVar] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        name, rest = line.split("=", 1)
        name = name.strip()
        if not _KEY.match(name):
            raise EnvContractError(f"line {lineno}: invalid key name")
        if name in result:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        vtype = "str"
        if comment:
            m = _TYPE_ANN.match(comment)
            if m:
                vtype = m.group(1).lower()
                if vtype not in TYPES:
                    raise EnvContractError(
                        f"line {lineno}: unknown type annotation for {name}"
                    )
        result[name] = EnvVar(name, value, vtype)
    return result


def _type_ok(vtype: str, value: str) -> bool:
    if vtype == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if vtype == "bool":
        return value.strip().lower() in _BOOLS
    if vtype == "url":
        p = urlparse(value.strip())
        return bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", value.strip())
    if vtype == "secret":
        return value != ""
    return True


def check_env(spec: Mapping[str, EnvVar], env: Mapping[str, str]) -> list[Issue]:
    """Compare a runtime mapping against the parsed contract."""
    issues: list[Issue] = []
    for name in sorted(spec):
        if name not in env:
            issues.append(Issue("missing", name, f"{name}: required key is missing"))
    for name in sorted(env):
        if name not in spec:
            issues.append(Issue("extra", name, f"{name}: undocumented key"))
            continue
        var = spec[name]
        value = env[name]
        if not isinstance(value, str) or not _type_ok(var.type, value):
            shown = MASK if var.sensitive else repr(value)
            issues.append(
                Issue(
                    "type_mismatch",
                    name,
                    f"{name}: expected {var.type}, got {shown}",
                )
            )
    return issues


def check_text(example_text: str, env: Mapping[str, str]) -> list[Issue]:
    return check_env(parse_env_example(example_text), env)


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    return "\n".join(["env contract: FAIL"] + [f"- [{i.kind}] {i.message}" for i in issues])
