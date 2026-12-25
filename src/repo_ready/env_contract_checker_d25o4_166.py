"""Check a runtime environment against a ``.env.example`` contract.

``parse_env_example(text)`` reads ``KEY=value`` lines.  Blank lines and full
line comments are ignored; values may be single or double quoted; an inline
annotation ``# type: int|bool|url|secret`` (or ``str``) declares the type.

``check_env(contract, env)`` returns a sorted list of :class:`Issue` records
for missing keys, undocumented extra keys and type mismatches.  Values of
secret-annotated or sensitive-named keys are never included in any message.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EnvSpec",
    "Issue",
    "MASK",
    "check_env",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")
_SENSITIVE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
_KEY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key: its example value, type and whether it is secret."""

    key: str
    type: str = "str"
    example: str = ""
    secret: bool = False


@dataclass(frozen=True)
class Issue:
    """One contract violation; ``kind`` is missing, extra or type."""

    kind: str
    key: str
    message: str


def is_sensitive(key: str) -> bool:
    """Return True when the key name suggests a secret."""
    return bool(_SENSITIVE.search(key))


def mask_value(value: object) -> str:
    """Return a fixed mask that reveals nothing about ``value``."""
    return MASK


def _parse_value(rest: str) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end != -1:
            return rest[1:end], rest[end + 1 :]
    if rest.startswith("#"):
        return "", rest
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _KEY.match(line)
        if not m:
            continue
        key = m.group(1)
        value, comment = _parse_value(m.group(2))
        tm = _TYPE.search(comment)
        typ = tm.group(1).lower() if tm else "str"
        if typ not in TYPES:
            typ = "str"
        specs[key] = EnvSpec(
            key=key,
            type=typ,
            example=value,
            secret=typ == "secret" or is_sensitive(key),
        )
    return specs


def _valid(typ: str, value: str) -> bool:
    value = value.strip()
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if typ == "bool":
        return value.lower() in _BOOLS
    if typ == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc) and " " not in value
    return True


def check_env(
    contract: Mapping[str, EnvSpec] | str, env: Mapping[str, object]
) -> list[Issue]:
    """Validate ``env`` against the contract; issues are sorted and masked."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            issues.append(Issue("missing", key, f"{key}: required key is missing"))
            continue
        if spec.type in ("str", "secret"):
            continue
        value = str(env[key])
        if not _valid(spec.type, value):
            shown = mask_value(value) if spec.secret else repr(value)
            issues.append(
                Issue("type", key, f"{key}: expected {spec.type}, got {shown}")
            )
    for key in sorted(k for k in env if k not in specs):
        issues.append(Issue("extra", key, f"{key}: undocumented key"))
    order = {"missing": 0, "extra": 1, "type": 2}
    return sorted(issues, key=lambda i: (order[i.kind], i.key))


def render_report(issues: list[Issue]) -> str:
    """Render issues as plain text, one per line."""
    if not issues:
        return "env contract OK\n"
    return "".join(f"[{i.kind}] {i.message}\n" for i in issues)
