"""Validate ``.env.template`` files before they are committed to a public repo.

Three problems are reported, each as a :class:`Finding`:

- ``duplicate_key``: a key is assigned more than once; every repeat after the
  first is reported with the line of the original assignment;
- ``missing_description``: a key has no description, meaning neither a
  non-empty ``#`` comment line directly above it (no blank line between) nor
  a trailing `` # comment`` on the assignment line itself;
- ``secret_value``: a value that looks like a real credential rather than a
  placeholder. Values are flagged when they match a well-known credential
  shape, or when the key name looks secret (``TOKEN``, ``PASSWORD``, ...) and
  the value is not an obvious placeholder. Values are never echoed in output.

Lines that are neither blank, comments, nor ``KEY=value`` assignments (with an
optional ``export`` prefix) are reported as ``invalid_line``. Values may be
wrapped in matching single or double quotes; an unterminated quote is
``invalid_line`` too.

Only the Python standard library is used and results are fully deterministic:
findings are ordered by line number, then code, then key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ENV_TEMPLATE",
    "FINDING_CODES",
    "SECRET_NAME_PARTS",
    "EnvTemplateReport",
    "Finding",
    "validate_env_template",
    "validate_env_template_file",
]

ENV_TEMPLATE = ".env.template"

FINDING_CODES: tuple[str, ...] = ("duplicate_key", "invalid_line", "missing_description", "secret_value")

# A key looks secret when one of its ``_``-separated parts is in this set.
SECRET_NAME_PARTS: frozenset[str] = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "PASSWD", "PASSWORD", "PRIVATE", "PWD", "SECRET", "TOKEN"}
)

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TRAILING_COMMENT = re.compile(r"\s+#\s*(.*)$")

# Lower-cased substrings that mark a value as an obvious placeholder.
_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "change_me",
    "change-me",
    "changeme",
    "dummy",
    "example",
    "placeholder",
    "redacted",
    "replace",
    "todo",
    "your",
)
_PLACEHOLDER_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^<[^<>]*>$"),  # <api-token>
    re.compile(r"^\$\{[^{}]*\}$"),  # ${API_TOKEN}
    re.compile(r"^(.)\1*$"),  # xxxx, ****, ...
)

# Shapes of real credentials that are flagged whatever the key is called.
_CREDENTIAL_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # cloud access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # source-host token
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),  # chat workspace token
    re.compile(r"\b[sr]k_live_[A-Za-z0-9]{16,}\b"),  # payment live key
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),  # PEM private key
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # signed JWT
)
# A URL with an embedded password; the password itself may still be a placeholder.
_URL_PASSWORD = re.compile(r"://[^/\s:@]+:([^/\s@]+)@")


@dataclass(frozen=True, order=True)
class Finding:
    """One problem found in a template, located by its 1-based line number."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvTemplateReport:
    """Result of validating one template text."""

    keys: tuple[str, ...]
    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_code(self, code: str) -> tuple[Finding, ...]:
        """Return the findings with ``code``, in report order."""
        if code not in FINDING_CODES:
            raise ValueError(f"unknown finding code: {code!r}")
        return tuple(finding for finding in self.findings if finding.code == code)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the report."""
        return {
            "ok": self.ok,
            "keys": list(self.keys),
            "findings": [
                {"line": f.line, "code": f.code, "key": f.key, "message": f.message} for f in self.findings
            ],
        }


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the right-hand side into ``(value, trailing_comment)``; ``None`` if malformed."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest.lstrip("#").strip()
    match = _TRAILING_COMMENT.search(raw)
    if match:
        return raw[: match.start()].strip(), match.group(1).strip()
    if raw.startswith("#"):
        return "", raw.lstrip("#").strip()
    return raw, ""


def _is_secret_name(key: str) -> bool:
    return any(part in SECRET_NAME_PARTS for part in key.upper().split("_"))


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return any(shape.match(lowered) for shape in _PLACEHOLDER_SHAPES)


def _looks_like_secret(key: str, value: str) -> bool:
    if any(shape.search(value) for shape in _CREDENTIAL_SHAPES):
        return True
    url = _URL_PASSWORD.search(value)
    if url and not _is_placeholder(url.group(1)):
        return True
    return _is_secret_name(key) and not _is_placeholder(value)


def validate_env_template(text: str) -> EnvTemplateReport:
    """Validate the contents of a ``.env.template`` file.

    Raises ``TypeError`` when ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    findings: list[Finding] = []
    first_seen: dict[str, int] = {}
    described = False  # whether the previous line was a non-empty comment

    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            described = False
            continue
        if line.startswith("#"):
            described = bool(line.lstrip("#").strip())
            continue

        has_description, described = described, False
        match = _ASSIGNMENT.match(line)
        parts = _split_value(match.group(2)) if match else None
        if match is None or parts is None:
            findings.append(Finding(number, "invalid_line", "", "line is not a KEY=value assignment"))
            continue

        key = match.group(1)
        value, comment = parts
        if key in first_seen:
            findings.append(
                Finding(number, "duplicate_key", key, f"{key} is already defined on line {first_seen[key]}")
            )
        else:
            first_seen[key] = number
        if not (has_description or comment):
            findings.append(Finding(number, "missing_description", key, f"{key} has no description comment"))
        if _looks_like_secret(key, value):
            findings.append(
                Finding(number, "secret_value", key, f"{key} holds a value that looks like a real secret")
            )

    return EnvTemplateReport(keys=tuple(first_seen), findings=tuple(sorted(findings)))


def validate_env_template_file(path: str | Path) -> EnvTemplateReport:
    """Read ``path`` as UTF-8 and validate it.

    Raises ``FileNotFoundError`` when ``path`` is not a file and
    ``UnicodeDecodeError`` when it is not valid UTF-8.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {path}")
    return validate_env_template(path.read_text(encoding="utf-8"))
