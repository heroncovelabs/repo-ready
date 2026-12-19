"""Scan config and env templates for secret-hygiene problems.

``scan_config_hygiene(file_map)`` takes a mapping of repository-relative paths
to file text and reports:

- hardcoded secrets in config files: well-known token shapes (AWS access key
  ids, GitHub and Slack tokens, private key blocks), credentials embedded in
  URLs, and secret-named keys (``PASSWORD``, ``API_KEY``, ``clientSecret``, ...)
  assigned a value that is not an obvious placeholder;
- overly permissive flags on non-comment lines: wildcard CORS origins and
  debug switches turned on;
- a missing root ``.gitignore``, or one that leaves ``.env`` files or private
  key files (``*.pem``, ``*.key``) unignored.

Every snippet goes through ``redact_snippet`` so raw secret values never
appear in a report. Only the Python standard library is used and results are
fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

__all__ = ["REDACTED", "HygieneFinding", "redact_snippet", "scan_config_hygiene"]

REDACTED = "[REDACTED]"

_CONFIG_SUFFIXES = frozenset({".cfg", ".conf", ".env", ".ini", ".json", ".properties", ".toml", ".yaml", ".yml"})
_CONFIG_NAMES = frozenset({"settings.py", "local_settings.py"})
_COMMENT_PREFIXES = ("#", ";", "//")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")

# Lower-cased substrings that mark a value as an obvious placeholder.
_PLACEHOLDER_MARKERS = ("change_me", "change-me", "changeme", "dummy", "example", "placeholder", "redacted", "replace", "your")
_PLACEHOLDER_SHAPES = (
    re.compile(r"^<[^<>]*>$"),  # <api-token>
    re.compile(r"^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?$"),  # ${API_TOKEN} or $API_TOKEN
    re.compile(r"^%\([^()]*\)s$"),  # %(api_token)s
    re.compile(r"^\{\{.*\}\}$"),  # {{ api_token }}
    re.compile(r"^(.)\1*$"),  # xxxx, ****, ...
    re.compile(r"^\d+$"),  # lifetimes and lengths such as TOKEN_TTL=3600
    re.compile(r"^(?:true|false|null|none|nil)$"),
)

# (rule, message, pattern) for token shapes that are secret wherever they appear.
_TOKEN_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", "AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", "GitHub token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b")),
    ("slack-token", "Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
)
_PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")
_URL_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?<![\w.-])(?P<key>[A-Za-z_][\w.-]*)[\"']?\s*[:=]\s*"
    r"(?:\"(?P<dq>[^\"]*)\"|'(?P<sq>[^']*)'|(?P<bare>[^\s\"',#;]+))"
)

_ENABLED = r"[\"']?(?:true|1|yes|on)\b"
_CORS_WILDCARD = re.compile(
    r"(?<![\w.-])(?:[\w.-]*cors[\w.-]*|[\w.-]*allow(?:ed)?[_-]?origins?)[\"']?\s*[:=]\s*\[?\s*[\"']?\*(?=[\"'\s,\]]|$)",
    re.IGNORECASE,
)
_CORS_ALLOW_ALL = re.compile(r"(?<![\w.-])[\w.-]*cors[\w.-]*allow[_-]?all[\w.-]*[\"']?\s*[:=]\s*" + _ENABLED, re.IGNORECASE)
_DEBUG_ENABLED = re.compile(r"(?<![\w.-])(?:[\w.-]*[_.-])?debug[\"']?\s*[:=]\s*" + _ENABLED, re.IGNORECASE)

GITIGNORE = ".gitignore"
# (gitignore pattern to recommend, sample file name it must ignore)
_GITIGNORE_REQUIREMENTS = ((".env", ".env"), ("*.pem", "server.pem"), ("*.key", "server.key"))


@dataclass(frozen=True)
class HygieneFinding:
    """One problem: ``line`` is 1-based, or 0 for file-level findings."""

    path: str
    line: int
    rule: str
    severity: str
    message: str
    snippet: str = ""


def _assignment_value(match: re.Match[str]) -> tuple[str, int, int]:
    for group in ("dq", "sq", "bare"):
        if match.group(group) is not None:
            return match.group(group), match.start(group), match.end(group)
    raise AssertionError("assignment regex always captures a value")


def _is_secret_name(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return any(shape.match(lowered) for shape in _PLACEHOLDER_SHAPES)


def _replace_spans(line: str, spans: list[tuple[int, int]]) -> str:
    for start, end in sorted(spans, reverse=True):
        if end > start:
            line = line[:start] + REDACTED + line[end:]
    return line


def redact_snippet(line: str) -> str:
    """Return ``line`` stripped, with every secret-looking value replaced by ``[REDACTED]``.

    Token shapes, URL passwords and all values assigned to secret-named keys
    are redacted, placeholders included, so the result is always safe to print.
    """
    for _, _, pattern in _TOKEN_RULES:
        line = pattern.sub(REDACTED, line)
    line = _replace_spans(line, [match.span("value") for match in _URL_CREDENTIALS.finditer(line)])
    spans = []
    for match in _ASSIGNMENT.finditer(line):
        if _is_secret_name(match.group("key")):
            _, start, end = _assignment_value(match)
            spans.append((start, end))
    return _replace_spans(line, spans).strip()


def _normalise(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_config_path(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return name.startswith(".env") or name in _CONFIG_NAMES or PurePosixPath(name).suffix in _CONFIG_SUFFIXES


def _scan_line(line: str) -> list[tuple[str, str, str]]:
    """Return ``(rule, severity, message)`` for every problem on one line."""
    problems = [(rule, "high", f"hardcoded {label}") for rule, label, pattern in _TOKEN_RULES if pattern.search(line)]
    if _PRIVATE_KEY.search(line):
        problems.append(("private-key-block", "high", "private key block committed in config"))
    if any(not _is_placeholder(match.group("value")) for match in _URL_CREDENTIALS.finditer(line)):
        problems.append(("url-credentials", "high", "password embedded in a connection URL"))
    if not problems:
        for match in _ASSIGNMENT.finditer(line):
            key = match.group("key")
            if _is_secret_name(key) and not _is_placeholder(_assignment_value(match)[0]):
                problems.append(("hardcoded-secret", "high", f"secret-named key {key!r} has a hardcoded value"))
                break

    if not line.lstrip().startswith(_COMMENT_PREFIXES):
        if _CORS_WILDCARD.search(line) or _CORS_ALLOW_ALL.search(line):
            problems.append(("permissive-cors", "medium", "CORS allows any origin"))
        if _DEBUG_ENABLED.search(line):
            problems.append(("debug-enabled", "medium", "debug mode is enabled"))
    return problems


def _gitignore_ignores(lines: list[str], sample: str) -> bool:
    ignored = False
    for raw in lines:
        pattern = raw.strip()
        if not pattern or pattern.startswith("#"):
            continue
        negated = pattern.startswith("!")
        pattern = pattern.lstrip("!").strip("/")
        if pattern.startswith("**/"):
            pattern = pattern[3:]
        if pattern and fnmatchcase(sample, pattern):
            ignored = not negated
    return ignored


def _scan_gitignore(file_map: Mapping[str, str]) -> list[HygieneFinding]:
    if GITIGNORE not in file_map:
        return [HygieneFinding(GITIGNORE, 0, "gitignore-missing", "medium", "no root .gitignore protects secrets")]
    lines = file_map[GITIGNORE].splitlines()
    return [
        HygieneFinding(GITIGNORE, 0, "gitignore-unprotected", "medium", f".gitignore does not ignore {pattern!r}")
        for pattern, sample in _GITIGNORE_REQUIREMENTS
        if not _gitignore_ignores(lines, sample)
    ]


def scan_config_hygiene(file_map: Mapping[str, str]) -> list[HygieneFinding]:
    """Scan ``file_map`` (repository-relative path -> text) and return sorted findings.

    Paths use ``/`` separators (backslashes are normalised); only config and
    env files are scanned line by line, while the root ``.gitignore`` is always
    checked. Findings are sorted by ``(path, line, rule, message)``.
    """
    normalised = {_normalise(path): text for path, text in file_map.items()}
    findings = _scan_gitignore(normalised)
    for path, text in normalised.items():
        if not _is_config_path(path):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            findings.extend(
                HygieneFinding(path, number, rule, severity, message, redact_snippet(line))
                for rule, severity, message in _scan_line(line)
            )
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.rule, finding.message))
