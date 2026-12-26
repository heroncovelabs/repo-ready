"""Deterministic ``.env.example`` vs runtime environment contract checker.

:func:`parse_env_example` reads ``KEY=value`` lines (comments, blank lines,
``export`` prefixes and quoted values are supported).  A type is declared with
an inline ``# type: int|bool|url|secret`` comment, either after the value or on
a comment line directly above the key; ``str`` is the default.  A ``# optional``
marker makes a key not required.

:func:`check_env` validates a mapping and returns sorted :class:`Issue`
objects: ``missing``, ``extra`` and ``type_mismatch``.  Values of keys that are
annotated ``secret`` or have a sensitive name are masked everywhere in the
diagnostics, so raw values never appear in messages or rendered output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvSpec",
    "Issue",
    "check_env",
    "check_env_text",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "render_issues",
]

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
MISSING, EXTRA, TYPE_MISMATCH = "missing", "extra", "type_mismatch"

_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|ACCESS_?KEY|SESSION", re.I
)
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(.*)$")
_TYPE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.I)
_OPTIONAL = re.compile(r"\boptional\b", re.I)
_TRUE = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str
    required: bool
    default: str
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class Issue:
    kind: str
    key: str
    message: str


def is_sensitive(name: str) -> bool:
    return bool(_SENSITIVE_NAME.search(name))


def mask_value(value: object) -> str:
    """Return a fixed mask; never any part of the value."""
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        out: list[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                tail = rest[i + 1 :]
                hash_at = tail.find("#")
                return "".join(out), tail[hash_at + 1 :] if hash_at >= 0 else ""
            out.append(ch)
            i += 1
        return rest[1:], ""  # unterminated quote: take the rest literally
    match = re.search(r"(?:^|\s)#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.end() :]
    return rest, ""


def _annotation(comment: str) -> tuple[str | None, bool]:
    found = _TYPE.search(comment)
    kind = found.group(1).lower() if found else None
    if kind is not None and kind not in TYPES:
        raise ValueError(f"unknown type annotation: {kind!r}")
    return kind, bool(_OPTIONAL.search(comment))


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    pending: tuple[str | None, bool] = (None, False)
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            pending = (None, False)
            continue
        if stripped.startswith("#"):
            kind, optional = _annotation(stripped[1:])
            if kind is not None or optional:
                pending = (kind or pending[0], optional or pending[1])
            continue
        found = _LINE.match(raw)
        if not found:
            pending = (None, False)
            continue
        name, rest = found.groups()
        value, comment = _split_value(rest)
        kind, optional = _annotation(comment)
        kind = kind or pending[0] or "str"
        optional = optional or pending[1]
        pending = (None, False)
        specs[name] = EnvSpec(name, kind, not optional, value, number)
    return specs


def _type_error(kind: str, value: str) -> str | None:
    """Return a reason (never containing the value) or None when valid."""
    if kind == "int":
        if not re.fullmatch(r"[+-]?\d+", value.strip()):
            return "expected an integer"
    elif kind == "bool":
        if value.strip().lower() not in _TRUE:
            return "expected a boolean (true/false/1/0/yes/no/on/off)"
    elif kind == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected a URL"
        if not parts.scheme or not parts.netloc or re.search(r"\s", value.strip()):
            return "expected a URL with scheme and host"
    elif kind == "secret":
        if not value:
            return "expected a non-empty secret"
    return None


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, object]) -> list[Issue]:
    """Validate ``env`` against ``specs``; issues are sorted deterministically."""
    issues: list[Issue] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                issues.append(Issue(MISSING, name, f"{name}: required key is missing"))
            continue
        value = "" if env[name] is None else str(env[name])
        reason = _type_error(spec.type, value)
        if reason:
            shown = mask_value(value) if spec.sensitive else repr(value[:40])
            issues.append(
                Issue(TYPE_MISMATCH, name, f"{name}: {reason} for type {spec.type}, got {shown}")
            )
    for name in env:
        if name not in specs:
            issues.append(Issue(EXTRA, str(name), f"{name}: key is not documented in .env.example"))
    order = {MISSING: 0, EXTRA: 1, TYPE_MISMATCH: 2}
    return sorted(issues, key=lambda i: (order[i.kind], i.key))


def check_env_text(example_text: str, env: Mapping[str, object]) -> list[Issue]:
    return check_env(parse_env_example(example_text), env)


def render_issues(issues: list[Issue]) -> str:
    """Render issues one per line (messages are already masked)."""
    return "\n".join(f"[{i.kind}] {i.message}" for i in issues)
