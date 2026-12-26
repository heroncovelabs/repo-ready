"""Deterministic validation of runtime environments against ``.env.example`` files."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping
from urllib.parse import urlparse

_SENSITIVE_PARTS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "API_KEY", "AUTH", "CREDENTIAL")
_TYPES = {"int", "bool", "url", "secret"}

@dataclass(frozen=True)
class EnvVariable:
    name: str
    example: str
    type: str | None = None

    @property
    def sensitive(self) -> bool:
        upper = self.name.upper()
        return self.type == "secret" or any(part in upper for part in _SENSITIVE_PARTS)

@dataclass(frozen=True)
class ValidationResult:
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    @property
    def errors(self) -> tuple[str, ...]:
        messages: list[str] = []
        messages.extend(f"missing required key: {key}" for key in self.missing)
        messages.extend(f"extra undocumented key: {key}" for key in self.extra)
        messages.extend(self.type_errors)
        return tuple(messages)

    def __bool__(self) -> bool:
        return self.valid

    def __str__(self) -> str:
        return "\n".join(self.errors) if self.errors else "valid"

EnvSpec = EnvVariable

def _split_comment(line: str) -> tuple[str, str | None]:
    quoted: str | None = None
    for index, char in enumerate(line):
        if char in "\"'":
            if quoted == char:
                quoted = None
            elif quoted is None:
                quoted = char
        elif char == "#" and quoted is None:
            return line[:index].rstrip(), line[index + 1 :].strip()
    return line.rstrip(), None

def parse_env_example(content: str) -> dict[str, EnvVariable]:
    """Parse .env.example text into an ordered mapping of variable specifications."""
    result: dict[str, EnvVariable] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        name, remainder = line.split("=", 1)
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            continue

        value_part, comment = _split_comment(remainder)
        value = value_part.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]

        annotation: str | None = None
        if comment:
            match = re.search(r"\btype\s*:\s*(int|bool|url|secret)\b", comment, re.I)
            if match:
                annotation = match.group(1).lower()
        result[name] = EnvVariable(name=name, example=value, type=annotation)
    return result

def _is_valid_type(value: object, kind: str | None) -> bool:
    if kind is None or kind == "secret":
        return isinstance(value, str)
    if kind == "int":
        if isinstance(value, bool):
            return False
        try:
            int(str(value).strip())
            return bool(str(value).strip())
        except (TypeError, ValueError):
            return False
    if kind == "bool":
        return str(value).strip().lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}
    if kind == "url":
        if not isinstance(value, str):
            return False
        parsed = urlparse(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    return True

def _display_value(spec: EnvVariable, value: object) -> str:
    return "***" if spec.sensitive else repr(value)

def validate_environment(
    contract: Mapping[str, EnvVariable] | str,
    candidate: Mapping[str, object],
) -> ValidationResult:
    """Validate a candidate mapping against parsed environment specifications."""
    specs = parse_env_example(contract) if isinstance(contract, str) else dict(contract)
    missing = tuple(sorted(set(specs) - set(candidate)))
    extra = tuple(sorted(set(candidate) - set(specs)))
    type_errors: list[str] = []

    for name in sorted(set(specs) & set(candidate)):
        spec = specs[name]
        value = candidate[name]
        if not _is_valid_type(value, spec.type):
            expected = spec.type or "string"
            type_errors.append(
                f"type mismatch for {name}: expected {expected}, got {_display_value(spec, value)}"
            )

    for name in extra:
        if any(part in name.upper() for part in _SENSITIVE_PARTS):
            # Keep sensitive extra values out of diagnostics entirely.
            continue

    return ValidationResult(missing=missing, extra=extra, type_errors=tuple(type_errors))

def check_environment(
    env_example: str | Mapping[str, EnvVariable],
    candidate: Mapping[str, object],
) -> ValidationResult:
    return validate_environment(env_example, candidate)

def validate(
    env_example: str | Mapping[str, EnvVariable],
    candidate: Mapping[str, object],
) -> ValidationResult:
    return validate_environment(env_example, candidate)
