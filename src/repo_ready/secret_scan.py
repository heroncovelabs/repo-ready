"""Deterministic, offline scanner for credential literals in a repository tree.

``scan_tree_for_secrets`` walks the repository without following symlinks,
skipping ``.git`` and ``.venv`` directories and binary files (any file whose
first 8 KiB contain a NUL byte), and reports four rules:

- ``aws_access_key``: an AWS access key id (``AKIA`` followed by 16 characters);
- ``github_pat``: a classic (``ghp_``) or fine-grained (``github_pat_``)
  GitHub personal access token;
- ``private_key``: a PEM ``-----BEGIN ... PRIVATE KEY-----`` header;
- ``bearer_token``: a ``Bearer`` token of at least 20 characters whose Shannon
  entropy reaches :data:`BEARER_MIN_ENTROPY` bits per character.

Matches never carry the raw secret: :class:`SecretMatch` only exposes a
redacted preview made of a short, non-secret prefix and a fixed-width mask.
"""

from __future__ import annotations

import math
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

AWS_ACCESS_KEY = "aws_access_key"
GITHUB_PAT = "github_pat"
PRIVATE_KEY = "private_key"
BEARER_TOKEN = "bearer_token"

SKIPPED_DIRS = frozenset({".git", ".venv"})
BINARY_SNIFF_BYTES = 8192
BEARER_MIN_ENTROPY = 3.5
PREVIEW_PREFIX_CHARS = 4
PREVIEW_MASK = "****"

_SPECIFIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (AWS_ACCESS_KEY, re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    (
        GITHUB_PAT,
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})"
            r"(?![A-Za-z0-9_])"
        ),
    ),
    (PRIVATE_KEY, re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
)
_BEARER_RE = re.compile(
    r"\bBearer\s+(?P<token>[A-Za-z0-9\-._~+/]{20,}=*)(?![A-Za-z0-9\-._~+/=])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SecretMatch:
    """A detected credential, identified by location and a redacted preview.

    ``line`` and ``column`` are 1-based. ``preview`` never contains the full
    matched secret, only its first few characters followed by a fixed mask.
    """

    rule_id: str
    relpath: str
    line: int
    column: int
    preview: str


def scan_tree_for_secrets(repo_root: Path) -> list[SecretMatch]:
    """Return secret matches under ``repo_root`` sorted by location and rule.

    Raises :class:`NotADirectoryError` if ``repo_root`` is not a directory.
    Unreadable, binary and non-regular files are skipped silently.
    """
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {repo_root}")

    matches: list[SecretMatch] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        base = Path(dirpath)
        for name in sorted(filenames):
            path = base / name
            text = _read_text_file(path)
            if text is None:
                continue
            matches.extend(_scan_text(path.relative_to(root).as_posix(), text))

    return sorted(matches, key=lambda m: (m.relpath, m.line, m.column, m.rule_id))


def _read_text_file(path: Path) -> str | None:
    """Return the decoded contents of a regular, non-binary file, else ``None``."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:BINARY_SNIFF_BYTES]:
        return None
    return data.decode("utf-8", errors="replace")


def _scan_text(relpath: str, text: str) -> list[SecretMatch]:
    """Return matches in ``text``; bearer tokens overlapping a specific rule are skipped."""
    matches: list[SecretMatch] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        claimed: list[tuple[int, int]] = []
        for rule_id, pattern in _SPECIFIC_RULES:
            for found in pattern.finditer(line):
                claimed.append(found.span())
                matches.append(
                    SecretMatch(rule_id, relpath, lineno, found.start() + 1, _redact(found.group()))
                )
        for found in _BEARER_RE.finditer(line):
            token = found.group("token")
            start, end = found.span("token")
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            if _shannon_entropy(token) < BEARER_MIN_ENTROPY:
                continue
            matches.append(SecretMatch(BEARER_TOKEN, relpath, lineno, start + 1, _redact(token)))
    return matches


def _redact(secret: str) -> str:
    """Keep a short prefix and replace the rest with a fixed-width mask."""
    return secret[:PREVIEW_PREFIX_CHARS] + PREVIEW_MASK


def _shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())
