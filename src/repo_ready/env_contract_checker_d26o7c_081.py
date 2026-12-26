"""Parse an example dotenv contract and check an explicit runtime mapping.

Every declaration is required; example values are not runtime defaults. This
parser handles single-line assignments and does not interpolate variables.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

ValueType = Literal["str", "int", "bool", "url", "secret"]
IssueCode = Literal["missing", "extra", "type_mismatch"]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_QUOTED = re.compile(r"""(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)')\s*(#.*)?""")
_INLINE_COMMENT = re.compile(r"(?:^|\s+)#")
_TYPE_PREFIX = re.compile(r"#\s*type\s*:", re.IGNORECASE)
_TYPE_ANNOTATION = re.compile(
    r"#\s*type\s*:\s*(int|bool|url|secret|str)(?:\s+#.*)?", re.IGNORECASE
)
_INTEGER = re.compile(r"[+-]?[0-9]+")
_BOOLEAN_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0"})
_DOUBLE_ESCAPES = {
    "\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t",
    "a": "\a", "b": "\b", "f": "\f", "v": "\v",
}
_SENSITIVE_WORDS = frozenset({
    "SECRET", "SECRETS", "TOKEN", "TOKENS", "PASSWORD", "PASSWORDS",
    "PASSWD", "PWD", "PASSPHRASE", "CREDENTIAL", "CREDENTIALS",
    "AUTHORIZATION", "BEARER", "DSN", "COOKIE",
})
_SENSITIVE_SUFFIXES = (
    "APIKEY", "ACCESSKEY", "PRIVATEKEY", "SIGNINGKEY", "ENCRYPTIONKEY",
    "CLIENTSECRET", "ACCESSTOKEN", "REFRESHTOKEN", "AUTHTOKEN",
    "CONNECTIONSTRING", "DATABASEURL",
)

class EnvContractParseError(ValueError):
    """A malformed declaration, reported without its source text."""

@dataclass(frozen=True)
class EnvVariable:
    """A declaration. Its example value is deliberately excluded from repr."""

    example_value: str = field(repr=False)
    value_type: ValueType = "str"

@dataclass(frozen=True)
class EnvIssue:
    """A diagnostic containing metadata only, never the supplied value."""

    code: IssueCode
    key: str | None
    expected_type: ValueType | None = None
    masked: bool = False

    @property
    def message(self) -> str:
        if self.code == "missing":
            return f"{self.key}: missing required variable"
        if self.code == "extra":
            if self.key is None:
                return "runtime mapping contains an invalid environment variable name"
            message = f"{self.key}: undocumented variable"
        else:
            message = f"{self.key}: expected {self.expected_type}"
        if self.masked:
            message += " (value: ***)"
        return message

    def __str__(self) -> str:
        return self.message

def _split_value(raw: str, line: int) -> tuple[str, str]:
    if raw.startswith(("'", '"')):
        match = _QUOTED.fullmatch(raw)
        if match is None:
            raise EnvContractParseError(f"line {line}: malformed quoted value")
        double, single, comment = match.groups()
        if double is not None:
            value = re.sub(
                r"\\(.)",
                lambda m: _DOUBLE_ESCAPES.get(m[1], m[0]),
                double,
            )
        else:
            value = re.sub(r"\\([\\'])", r"\1", single)
        return value, comment or ""

    # In unquoted values, a hash starts a comment only at the start or
    # after whitespace. This preserves, for example, URL fragments.
    comment_start = _INLINE_COMMENT.search(raw)
    if comment_start is not None:
        return raw[:comment_start.start()].rstrip(), raw[comment_start.end() - 1:]
    return raw.rstrip(), ""

def parse_env_example(text: str) -> dict[str, EnvVariable]:
    """Parse dotenv text; reject duplicate keys and invalid type annotations.

    Accepts blank lines, comments, optional ``export``, quoted values, and
    trailing ``# type: ...`` annotations. Untyped values are strings.
    Parse errors report only a line number and a fixed explanation.
    """
    contract: dict[str, EnvVariable] = {}
    for line_number, raw_line in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assignment = _ASSIGNMENT.fullmatch(line)
        if assignment is None:
            raise EnvContractParseError(f"line {line_number}: expected NAME=value")
        key, raw = assignment.groups()
        if key in contract:
            raise EnvContractParseError(f"line {line_number}: duplicate variable")
        value, comment = _split_value(raw, line_number)
        value_type: ValueType = "str"
        if _TYPE_PREFIX.match(comment):
            annotation = _TYPE_ANNOTATION.fullmatch(comment)
            if annotation is None:
                raise EnvContractParseError(f"line {line_number}: invalid type annotation")
            value_type = cast(ValueType, annotation[1].lower())
        contract[key] = EnvVariable(value, value_type)
    return contract

def load_env_example(path: str | Path) -> dict[str, EnvVariable]:
    """Read a UTF-8 dotenv example from an explicit path."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise EnvContractParseError("example file must be UTF-8") from None
    return parse_env_example(text)

def _sensitive_name(key: str) -> bool:
    # Split snake case, camel case, and acronym-to-word transitions.
    expanded = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", key)
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", expanded)
    words = re.findall(r"[A-Z]+", expanded.upper())
    return bool(_SENSITIVE_WORDS.intersection(words)) or "".join(words).endswith(
        _SENSITIVE_SUFFIXES
    )

def _is_url(value: str) -> bool:
    """Require an absolute URL with a scheme, a host, and a valid optional port."""
    if any(char.isspace() or ord(char) < 32 or char in "\\\x7f" for char in value):
        return False
    try:
        parsed = urlsplit(value)
        parsed.port  # Access validates the range and numeric syntax.
        return bool(parsed.scheme and parsed.hostname)
    except ValueError:
        return False

def _matches(value: object, value_type: ValueType) -> bool:
    if not isinstance(value, str):
        return False
    if value_type == "int":
        return _INTEGER.fullmatch(value) is not None
    if value_type == "bool":
        return value.lower() in _BOOLEAN_VALUES
    if value_type == "url":
        return _is_url(value)
    if value_type == "secret":
        return bool(value.strip())
    return True

def validate_env(
    contract: Mapping[str, EnvVariable], candidate: Mapping[str, str]
) -> list[EnvIssue]:
    """Return issues sorted by key, plus one summary for any invalid names.

    Missing means absent, not empty. An empty value is permitted for ``str``
    only. Booleans are case-insensitive and accept true/false, yes/no, on/off,
    and 1/0. Candidate values are never included in diagnostics.
    """
    keys = set(contract) | set(candidate)
    names = sorted(key for key in keys if isinstance(key, str) and _NAME.fullmatch(key))
    issues: list[EnvIssue] = []
    for key in names:
        if key not in contract:
            issues.append(EnvIssue("extra", key, masked=_sensitive_name(key)))
        else:
            value_type = contract[key].value_type
            if key not in candidate:
                issues.append(EnvIssue("missing", key, value_type))
            elif not _matches(candidate[key], value_type):
                issues.append(
                    EnvIssue(
                        "type_mismatch",
                        key,
                        value_type,
                        masked=value_type == "secret" or _sensitive_name(key),
                    )
                )
    if len(names) != len(keys):
        # Malformed names can themselves contain pasted values or control text.
        issues.append(EnvIssue("extra", None))
    return issues

def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> list[EnvIssue]:
    """Parse example text and return validation issues for the candidate."""
    return validate_env(parse_env_example(example_text), candidate)
