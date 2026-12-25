"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text into :class:`Spec` entries.
Comments and blank lines are skipped, values may be single or double quoted,
and an inline ``# type: int|bool|url|secret|str`` annotation (or a ``# type:``
comment on the line above) sets the key's type.  A key whose example value is
empty and whose annotation does not say ``optional`` is required.

``check_env`` validates a candidate mapping and returns a :class:`Report` with
sorted issues for missing keys, undocumented extra keys and type mismatches.
Values of secret-annotated or sensitive-named keys are always masked, and no
diagnostic ever contains a raw secret.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractError",
    "Issue",
    "Report",
    "Spec",
    "check_env",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")
_SENSITIVE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"type\s*:\s*([A-Za-z]+)(?:\s*,?\s*(optional))?", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file is malformed."""


@dataclass(frozen=True)
class Spec:
    key: str
    type: str = "str"
    default: str = ""
    required: bool = True
    sensitive: bool = False


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


@dataclass(frozen=True)
class Report:
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.issues

    def render(self) -> str:
        if self.ok:
            return "ok"
        return "\n".join(f"{i.kind}: {i.key}: {i.message}" for i in self.issues)


def is_sensitive_name(key: str) -> bool:
    return bool(_SENSITIVE.search(key))


def mask_value(value: object) -> str:
    """Return a fixed mask that reveals neither the value nor its length."""
    return MASK


def _split_value(raw: str) -> tuple[str, str]:
    """Split ``raw`` into (value, trailing comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        out = []
        i = 1
        while i < len(raw):
            c = raw[i]
            if quote == '"' and c == "\\" and i + 1 < len(raw):
                out.append(raw[i + 1])
                i += 2
                continue
            if c == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError("unexpected text after quoted value")
                return "".join(out), rest[1:].strip()
            out.append(c)
            i += 1
        raise ValueError("unterminated quoted value")
    if raw.startswith("#"):
        return "", raw[1:].strip()
    m = re.search(r"\s#", raw)
    if m:
        return raw[: m.start()].strip(), raw[m.end() :].strip()
    return raw, ""


def _type_of(comment: str) -> tuple[str | None, bool]:
    m = _TYPE_RE.search(comment)
    if not m:
        return None, False
    t = m.group(1).lower()
    if t not in TYPES:
        raise ValueError(f"unknown type {t!r}")
    return t, bool(m.group(2))


def parse_env_example(text: str) -> dict[str, Spec]:
    """Parse ``.env.example`` text into a ``{key: Spec}`` mapping."""
    specs: dict[str, Spec] = {}
    pending: tuple[str | None, bool] = (None, False)
    for no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            pending = (None, False)
            continue
        if s.startswith("#"):
            try:
                t = _type_of(s[1:])
            except ValueError as exc:
                raise EnvContractError(f"line {no}: {exc}") from None
            if t[0]:
                pending = t
            continue
        if s.startswith("export "):
            s = s[7:].lstrip()
        key, sep, rest = s.partition("=")
        key = key.strip()
        if not sep or not _KEY.match(key):
            raise EnvContractError(f"line {no}: invalid assignment")
        if key in specs:
            raise EnvContractError(f"line {no}: duplicate key {key}")
        try:
            default, comment = _split_value(rest)
            t, optional = _type_of(comment)
        except ValueError as exc:
            # never echo the line: it may contain a secret
            raise EnvContractError(f"line {no}: {exc}") from None
        if t is None:
            t, optional = pending
        pending = (None, False)
        t = t or "str"
        specs[key] = Spec(
            key=key,
            type=t,
            default=default,
            required=not optional and default == "",
            sensitive=t == "secret" or is_sensitive_name(key),
        )
    return specs


def _type_error(spec: Spec, value: str) -> str | None:
    t = spec.type
    if t == "int":
        if not re.fullmatch(r"[+-]?\d+", value.strip()):
            return "expected int"
    elif t == "bool":
        if value.strip().lower() not in _BOOLS:
            return "expected bool"
    elif t == "url":
        try:
            p = urlsplit(value.strip())
        except ValueError:
            return "expected url"
        if not p.scheme or not p.netloc or re.search(r"\s", value.strip()):
            return "expected url"
    elif t == "secret":
        if value == "":
            return "expected non-empty secret"
    return None


def check_env(
    specs: Mapping[str, Spec], env: Mapping[str, str], *, allow_extra: bool = False
) -> Report:
    """Validate ``env`` against ``specs``; issues are sorted and masked."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env or (spec.required and env[key] == ""):
            if spec.required:
                issues.append(Issue("missing", key, "required key is not set"))
            continue
        value = str(env[key])
        if value == "" and not spec.required and spec.type != "secret":
            continue
        err = _type_error(spec, value)
        if err:
            shown = MASK if spec.sensitive else repr(value)
            issues.append(Issue("type", key, f"{err}, got {shown}"))
    if not allow_extra:
        for key in sorted(set(env) - set(specs)):
            shown = MASK if is_sensitive_name(key) else repr(str(env[key]))
            issues.append(Issue("extra", key, f"undocumented key (value {shown})"))
    order = {"missing": 0, "extra": 1, "type": 2}
    issues.sort(key=lambda i: (order[i.kind], i.key))
    return Report(tuple(issues))
