"""Pre-commit and pre-dispatch guard against secrets leaking out of a change.

``run_preflight(files, stage=..., visibility=...)`` scans a mapping of
repository-relative paths to the contents about to be committed (stage
``"pre-commit"``) or handed off with a Graded job (stage ``"pre-dispatch"``).
Contents are ``str`` or ``bytes`` (decoded as UTF-8 with replacement); nothing
is read from disk.  Three rules are applied:

- ``credential-file``: the path itself names a file that should never be
  committed, such as ``.env``, ``id_rsa``, ``*.pem`` or ``.git-credentials``.
  Template files (``.env.example``, ``.env.sample``, ...) are exempt.
- ``private-key-header``: a PEM or PGP private key block header.
- ``high-entropy-token``: a run of at least ``min_token_length`` base64/hex
  characters that mixes letters and digits and whose Shannon entropy reaches
  ``entropy_threshold`` bits per character.  Pure hex runs are judged against
  two thirds of the threshold, since a hex digit carries 4 bits instead of 6.

Content that contains a NUL byte is treated as binary and only checked by
path.  A line containing ``preflight: allow`` (any case) is never reported.

Findings never carry a secret: ``redacted`` keeps at most four leading
characters followed by a fixed mask.  Findings are de-duplicated and sorted,
so the report depends only on the arguments.

A public repo blocks on every finding.  A private repo blocks on private keys
and credential files but reports high-entropy tokens as warnings only, since
that rule is a heuristic.

Errors
------
``TypeError`` for a non-mapping ``files``, a non-string path, content that is
neither ``str`` nor ``bytes`` and non-numeric options.  ``ValueError`` for a
blank, absolute or escaping path, an unknown stage or visibility and
out-of-range options.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "PRE_COMMIT",
    "PRE_DISPATCH",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "PreflightFinding",
    "PreflightReport",
    "is_credential_file",
    "run_preflight",
    "shannon_entropy",
]

PRE_COMMIT = "pre-commit"
PRE_DISPATCH = "pre-dispatch"
PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
_STAGES = (PRE_COMMIT, PRE_DISPATCH)
_VISIBILITIES = (PUBLIC_REPO, PRIVATE_REPO)

RULE_CREDENTIAL_FILE = "credential-file"
RULE_PRIVATE_KEY = "private-key-header"
RULE_HIGH_ENTROPY = "high-entropy-token"
_HEURISTIC_RULES = frozenset({RULE_HIGH_ENTROPY})

DEFAULT_ENTROPY_THRESHOLD = 4.0
DEFAULT_MIN_TOKEN_LENGTH = 20
_MIN_TOKEN_LENGTH_FLOOR = 8
_HEX_ENTROPY_FACTOR = 4 / 6

_SIGNATURE = "The Ormas team"
_MASK = "*" * 8
_ALLOW_MARKER = "preflight: allow"

# Lower-cased file-name globs for files that hold credentials by convention.
_CREDENTIAL_FILE_GLOBS = (
    ".env",
    ".env.*",
    "*.env",
    ".git-credentials",
    ".htpasswd",
    ".netrc",
    ".pgpass",
    "_netrc",
    "credentials",
    "credentials.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "*.jks",
    "*.key",
    "*.keystore",
    "*.p12",
    "*.pem",
    "*.pfx",
)
_TEMPLATE_MARKERS = ("dist", "example", "sample", "template")

_PRIVATE_KEY_HEADER = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
_TOKEN = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/=_-]+(?![A-Za-z0-9+/=_-])")
_HEX = re.compile(r"[0-9a-fA-F]+")


@dataclass(frozen=True, order=True)
class PreflightFinding:
    """One finding; ``line`` and ``column`` are 1-based, or 0 for path findings."""

    path: str
    line: int
    column: int
    rule: str
    redacted: str
    message: str


@dataclass(frozen=True)
class PreflightReport:
    """Every finding for one stage and repository visibility."""

    stage: str
    visibility: str
    findings: tuple[PreflightFinding, ...]

    @property
    def blocking(self) -> tuple[PreflightFinding, ...]:
        """Findings that stop the commit or dispatch."""
        if self.visibility == PUBLIC_REPO:
            return self.findings
        return tuple(f for f in self.findings if f.rule not in _HEURISTIC_RULES)

    @property
    def warnings(self) -> tuple[PreflightFinding, ...]:
        """Findings reported without blocking."""
        blocking = set(self.blocking)
        return tuple(f for f in self.findings if f not in blocking)

    @property
    def passed(self) -> bool:
        return not self.blocking

    def render(self) -> str:
        """Return a plain-text summary that never contains a raw secret."""
        status = "passed" if self.passed else "blocked"
        lines = [
            f"Secret preflight ({self.stage}, {self.visibility}): {status}",
            f"{len(self.blocking)} blocking, {len(self.warnings)} warning(s)",
        ]
        blocking = set(self.blocking)
        for finding in self.findings:
            level = "BLOCK" if finding in blocking else "WARN"
            location = finding.path if finding.line == 0 else f"{finding.path}:{finding.line}:{finding.column}"
            lines.append(f"  {level} {location} [{finding.rule}] {finding.message} ({finding.redacted})")
        lines.append(f"-- {_SIGNATURE}")
        return "\n".join(lines)


def shannon_entropy(text: str) -> float:
    """Return the Shannon entropy of ``text`` in bits per character."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if not text:
        return 0.0
    length = len(text)
    return -sum(count / length * math.log2(count / length) for count in sorted(Counter(text).values()))


def is_credential_file(path: str) -> bool:
    """Return whether ``path`` names a conventional credential file."""
    name = PurePosixPath(_normalize_path(path)).name.lower()
    if any(marker in name.split(".") for marker in _TEMPLATE_MARKERS):
        return False
    return any(fnmatchcase(name, pattern) for pattern in _CREDENTIAL_FILE_GLOBS)


def run_preflight(
    files: Mapping[str, str | bytes],
    *,
    stage: str = PRE_COMMIT,
    visibility: str = PUBLIC_REPO,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    min_token_length: int = DEFAULT_MIN_TOKEN_LENGTH,
) -> PreflightReport:
    """Scan ``files`` and return a :class:`PreflightReport`."""
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    if stage not in _STAGES:
        raise ValueError(f"stage must be one of {_STAGES}, got {stage!r}")
    if visibility not in _VISIBILITIES:
        raise ValueError(f"visibility must be one of {_VISIBILITIES}, got {visibility!r}")
    if isinstance(entropy_threshold, bool) or not isinstance(entropy_threshold, (int, float)):
        raise TypeError("entropy_threshold must be a number")
    if not math.isfinite(entropy_threshold) or entropy_threshold <= 0:
        raise ValueError("entropy_threshold must be a positive finite number")
    if isinstance(min_token_length, bool) or not isinstance(min_token_length, int):
        raise TypeError("min_token_length must be an integer")
    if min_token_length < _MIN_TOKEN_LENGTH_FLOOR:
        raise ValueError(f"min_token_length must be at least {_MIN_TOKEN_LENGTH_FLOOR}")

    findings: set[PreflightFinding] = set()
    for raw_path, content in files.items():
        path = _normalize_path(raw_path)
        text = _decode(path, content)
        if is_credential_file(path):
            findings.add(
                PreflightFinding(path, 0, 0, RULE_CREDENTIAL_FILE, PurePosixPath(path).name, "credential file staged")
            )
        if "\x00" in text:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            if _ALLOW_MARKER in line.lower():
                continue
            findings.update(_scan_line(path, line_no, line, entropy_threshold, min_token_length))
    return PreflightReport(stage, visibility, tuple(sorted(findings)))


def _scan_line(
    path: str, line_no: int, line: str, entropy_threshold: float, min_token_length: int
) -> list[PreflightFinding]:
    found = []
    key_spans = []
    for match in _PRIVATE_KEY_HEADER.finditer(line):
        key_spans.append(match.span())
        found.append(
            PreflightFinding(
                path, line_no, match.start() + 1, RULE_PRIVATE_KEY, _redact(match.group()), "private key header"
            )
        )
    for match in _TOKEN.finditer(line):
        token = match.group()
        if any(start <= match.start() < end for start, end in key_spans):
            continue
        if _is_high_entropy(token, entropy_threshold, min_token_length):
            found.append(
                PreflightFinding(
                    path, line_no, match.start() + 1, RULE_HIGH_ENTROPY, _redact(token), "high-entropy token literal"
                )
            )
    return found


def _is_high_entropy(token: str, entropy_threshold: float, min_token_length: int) -> bool:
    if len(token) < min_token_length:
        return False
    if not any(c.isdigit() for c in token) or not any(c.isalpha() for c in token):
        return False
    threshold = entropy_threshold * _HEX_ENTROPY_FACTOR if _HEX.fullmatch(token) else entropy_threshold
    return shannon_entropy(token) >= threshold


def _normalize_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise ValueError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must not escape the repository: {path!r}")
    return "/".join(parts)


def _decode(path: str, content: object) -> str:
    if isinstance(content, bytes):
        return content.decode("utf-8", errors="replace")
    if isinstance(content, str):
        return content
    raise TypeError(f"content for {path!r} must be str or bytes, got {type(content).__name__}")


def _redact(secret: str) -> str:
    return secret[: min(4, len(secret) // 4)] + _MASK
