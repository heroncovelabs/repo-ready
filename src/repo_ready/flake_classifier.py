"""Deterministic classifier for CI test-failure logs.

``classify_failure_log`` scans a log line by line and assigns one category:

- ``dependency_error``: missing modules or unresolvable packages;
- ``syntax_or_type``: syntax, indentation, name, attribute or type errors;
- ``timeout``: timeouts and exceeded deadlines;
- ``env_flake``: transient environment problems (network, ports, disk, fds);
- ``assertion_regression``: assertion failures pointing at a real regression;
- ``unknown``: nothing recognisable was found.

When several categories match, the first one in the list above wins, because
root causes such as a missing dependency usually cascade into later symptoms.
Evidence lines are stripped of ANSI codes, have credential-like values
redacted, and are truncated, so the result is safe to post in a PR comment.

``failure_fingerprint`` hashes a test id and a normalised failure message so
that the same failure groups together across runs despite volatile details
such as numbers, memory addresses and temporary paths.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

DEPENDENCY_ERROR = "dependency_error"
SYNTAX_OR_TYPE = "syntax_or_type"
TIMEOUT = "timeout"
ENV_FLAKE = "env_flake"
ASSERTION_REGRESSION = "assertion_regression"
UNKNOWN = "unknown"

MAX_EVIDENCE_LINES = 10
MAX_EVIDENCE_CHARS = 240

# Ordered by priority: the first category with a matching line wins.
CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        DEPENDENCY_ERROR,
        re.compile(
            r"\bModuleNotFoundError\b|\bImportError\b|\bNo module named\b"
            r"|Could not find a version that satisfies|No matching distribution found"
            r"|\bResolutionImpossible\b|\bERESOLVE\b|Cannot find module",
            re.IGNORECASE,
        ),
    ),
    (
        SYNTAX_OR_TYPE,
        re.compile(
            r"\b(?:SyntaxError|IndentationError|TabError|TypeError|NameError"
            r"|AttributeError)\b|\berror TS\d+\b"
        ),
    ),
    (
        TIMEOUT,
        re.compile(
            r"\bTimeoutError\b|\btimed out\b|\bTimeout\b|\bdeadline exceeded\b"
            r"|\bETIMEDOUT\b",
            re.IGNORECASE,
        ),
    ),
    (
        ENV_FLAKE,
        re.compile(
            r"\bConnection(?:Reset|Refused|Aborted)Error\b|\bBrokenPipeError\b"
            r"|\bconnection (?:refused|reset)\b|\bAddress already in use\b"
            r"|Temporary failure in name resolution|Name or service not known"
            r"|No space left on device|Too many open files"
            r"|Resource temporarily unavailable|\b503 Service Unavailable\b"
            r"|\bECONNRESET\b|\bECONNREFUSED\b",
            re.IGNORECASE,
        ),
    ),
    (
        ASSERTION_REGRESSION,
        re.compile(r"\bAssertionError\b|^E\s+assert\b|^\s*assert\b|\bexpected\b.*\bgot\b"),
    ),
)

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b((?:[a-z0-9_]*_)?(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)"
        r"\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"
    ),
    re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]+)"),
    re.compile(r"(?i)(://[^/\s:@]+:)([^@\s/]+)(?=@)"),
    re.compile(r"()\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"()\b(?:ghp|gho|ghs|ghu|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"()\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
)
REDACTED = "[REDACTED]"

HEX_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
TMP_PATH_RE = re.compile(r"(?:/tmp|/var/folders)/\S*")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class FailureClassification:
    """Outcome of :func:`classify_failure_log`.

    ``category`` is one of the module-level category constants and
    ``evidence`` holds the sanitised log lines, in log order, that matched it.
    """

    category: str
    evidence: tuple[str, ...]

    @property
    def is_flaky(self) -> bool:
        """Whether the failure is likely transient and worth a retry."""
        return self.category in (ENV_FLAKE, TIMEOUT)


def classify_failure_log(log_text: str) -> FailureClassification:
    """Classify a failure log into a single category with evidence lines.

    ``bytes`` are decoded as UTF-8 with replacement characters; any other
    non-``str`` input raises ``TypeError``. Empty or unrecognised logs yield
    the ``unknown`` category with no evidence.
    """
    if isinstance(log_text, bytes):
        log_text = log_text.decode("utf-8", errors="replace")
    if not isinstance(log_text, str):
        raise TypeError(f"log_text must be str, not {type(log_text).__name__}")

    matches: dict[str, list[str]] = {category: [] for category, _ in CATEGORY_PATTERNS}
    for raw_line in log_text.splitlines():
        line = ANSI_RE.sub("", raw_line).rstrip()
        if not line.strip():
            continue
        for category, pattern in CATEGORY_PATTERNS:
            if pattern.search(line):
                matches[category].append(line)

    for category, _ in CATEGORY_PATTERNS:
        lines = matches[category]
        if lines:
            evidence = tuple(_sanitise(line) for line in lines[:MAX_EVIDENCE_LINES])
            return FailureClassification(category, evidence)
    return FailureClassification(UNKNOWN, ())


def failure_fingerprint(test_id: str, message: str) -> str:
    """Return a stable 16-hex-digit fingerprint for a test failure.

    The message is normalised before hashing: ANSI codes are removed, memory
    addresses, UUIDs, temporary paths and numbers are replaced by placeholders
    and whitespace is collapsed. Non-``str`` arguments raise ``TypeError``.
    """
    if not isinstance(test_id, str) or not isinstance(message, str):
        raise TypeError("test_id and message must both be str")
    normalised = ANSI_RE.sub("", message)
    normalised = UUID_RE.sub("<uuid>", normalised)
    normalised = HEX_ADDRESS_RE.sub("<addr>", normalised)
    normalised = TMP_PATH_RE.sub("<tmp>", normalised)
    normalised = NUMBER_RE.sub("<n>", normalised)
    normalised = WHITESPACE_RE.sub(" ", normalised).strip()
    payload = f"{test_id.strip()}\x00{normalised}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:16]


def _sanitise(line: str) -> str:
    """Redact credential-like values and truncate an evidence line."""
    for pattern in SECRET_PATTERNS:
        line = pattern.sub(lambda m: m.group(1) + REDACTED, line)
    line = line.strip()
    if len(line) > MAX_EVIDENCE_CHARS:
        line = line[: MAX_EVIDENCE_CHARS - 3] + "..."
    return line
