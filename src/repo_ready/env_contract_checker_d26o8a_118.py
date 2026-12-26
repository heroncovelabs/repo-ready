"""Check a runtime environment mapping against a ``.env.example`` contract.

Line format: ``KEY=value  # type: int|bool|url|secret``; ``# optional`` may be
added to the trailing comment (``# type: int, optional``).  Blank lines and
full-line comments are ignored; values may be single or double quoted.
Malformed lines, unknown annotations and duplicate keys raise ``ValueError``.

Values of secret-annotated or sensitive-named keys (and URLs carrying
credentials) are never put in diagnostics; they are shown as ``***``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

MASK = "***"
TYPES = ("int", "bool", "url", "secret")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|_KEY$|^KEY$)", re.I
)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://[^\s/?#]+[^\s]*$")


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str | None = None
    required: bool = True
    default: str = ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_RE.search(name))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return (value, trailing comment text) from the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        end = rest.find(q, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quote")
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], tail[1:].strip()
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end() :].strip()
    return rest, ""


def _parse_annotation(comment: str, lineno: int) -> tuple[str | None, bool]:
    typ: str | None = None
    required = True
    if not comment:
        return typ, required
    m = re.match(r"^type\s*:\s*(.*)$", comment, re.I)
    body = m.group(1) if m else comment
    if not m and comment.strip().lower() != "optional":
        return None, True  # plain comment
    for tok in [t.strip().lower() for t in body.split(",")]:
        if tok == "optional":
            required = False
        elif tok in TYPES and typ is None:
            typ = tok
        else:
            raise ValueError(f"line {lineno}: invalid annotation {tok!r}")
    return typ, required


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key, rest = line.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        typ, required = _parse_annotation(comment, lineno)
        specs[key] = EnvSpec(key, typ, required, value)
    return specs


def _type_ok(typ: str | None, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        return _URL_RE.match(value.strip()) is not None
    if typ == "secret":
        return value != ""
    return True


def _show(spec: EnvSpec, value: str) -> str:
    if spec.sensitive or (spec.type == "url" and "@" in value):
        return MASK
    return repr(value)


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Finding]:
    """Deterministic (sorted) findings; raw sensitive values never appear."""
    out: list[Finding] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                out.append(Finding("missing", name, f"{name}: required key is missing"))
            continue
        value = env[name]
        if not isinstance(value, str):
            value = str(value)
        if not _type_ok(spec.type, value):
            out.append(
                Finding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {_show(spec, value)}",
                )
            )
    for name in sorted(set(env) - set(specs)):
        out.append(Finding("extra", name, f"{name}: undocumented key"))
    return out


def check_env_example(example_text: str, env: Mapping[str, str]) -> list[Finding]:
    return check_env(parse_env_example(example_text), env)


def format_report(findings: list[Finding]) -> str:
    if not findings:
        return "OK: environment matches contract"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
