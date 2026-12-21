"""Scan text diffs for high-confidence secrets in a public repo or private repo.

``scan_diff(diff_text, allowlist=())`` is a pure, offline, standard-library
scan of a unified diff.  Only added lines (``+``) are inspected; context,
removed and header lines are ignored, so a Graded review never flags a secret
that a change deletes.  Three families of high-confidence patterns are built
in: well-known API key formats, private key block headers and bearer tokens.

Allowlist
---------
Each allowlist entry is either a ``str`` (the exact secret text to permit) or
a compiled :class:`re.Pattern` (permitted when it fully matches the secret).
A line containing the marker ``secret-scan: allow`` is also skipped.

Output
------
Findings never carry the secret itself, only a redacted form: at most four
leading characters followed by a fixed ``********`` mask.  Line numbers are
the 1-based line numbers of the new file when hunk headers are present and
the 1-based position within the text otherwise.  Findings are de-duplicated
and sorted by ``(path, line, column, rule)``.

Errors
------
``TypeError`` for a non-string ``diff_text``, a non-iterable or string
``allowlist`` and an allowlist entry that is neither ``str`` nor compiled
pattern.  ``ValueError`` for an empty allowlist string.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["SecretFinding", "scan_diff", "ALLOW_MARKER"]

ALLOW_MARKER = "secret-scan: allow"
_MASK = "*" * 8
_MAX_REVEALED = 4

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

# (rule name, regex); the secret is the named group ``secret``.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github-token", re.compile(r"\b(?P<secret>gh[pousr]_[A-Za-z0-9]{36,255})\b")),
    ("slack-token", re.compile(r"\b(?P<secret>xox[abprs]-[A-Za-z0-9-]{10,72})\b")),
    ("stripe-live-key", re.compile(r"\b(?P<secret>[sr]k_live_[A-Za-z0-9]{24,99})\b")),
    ("google-api-key", re.compile(r"\b(?P<secret>AIza[0-9A-Za-z_-]{35})(?![0-9A-Za-z_-])")),
    (
        "private-key-block",
        re.compile(
            r"(?P<secret>-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?"
            r"PRIVATE KEY(?: BLOCK)?-----)"
        ),
    ),
    (
        "bearer-token",
        re.compile(r"\b[Bb]earer[ \t]+(?P<secret>[A-Za-z0-9._~+/=-]{20,})"),
    ),
)

_PLACEHOLDER_RE = re.compile(r"^(?:x+|\*+|\.+|-+)$", re.IGNORECASE)


@dataclass(frozen=True)
class SecretFinding:
    """One secret match in an added diff line, located but never revealed."""

    path: str
    line: int
    column: int
    rule: str
    redacted: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "rule": self.rule,
            "redacted": self.redacted,
        }


def _redact(secret: str) -> str:
    revealed = min(_MAX_REVEALED, len(secret) // 4)
    return secret[:revealed] + _MASK


def _validate_allowlist(
    allowlist: Iterable[str | re.Pattern[str]],
) -> tuple[list[str], list[re.Pattern[str]]]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of strings or compiled patterns")
    exact: list[str] = []
    patterns: list[re.Pattern[str]] = []
    for entry in allowlist:
        if isinstance(entry, str):
            if not entry:
                raise ValueError("allowlist strings must not be empty")
            exact.append(entry)
        elif isinstance(entry, re.Pattern):
            patterns.append(entry)
        else:
            raise TypeError("allowlist entries must be str or compiled patterns")
    return exact, patterns


def _is_allowed(secret: str, exact: list[str], patterns: list[re.Pattern[str]]) -> bool:
    if secret in exact:
        return True
    return any(p.fullmatch(secret) is not None for p in patterns)


def _path_from_header(header: str) -> str:
    """Return the new-file path from a ``+++`` header line."""
    text = header[4:].split("\t", 1)[0].strip()
    if text.startswith("b/"):
        text = text[2:]
    return text.replace("\\", "/")


def scan_diff(
    diff_text: str,
    allowlist: Iterable[str | re.Pattern[str]] = (),
) -> list[SecretFinding]:
    """Return redacted findings for secrets on added lines of ``diff_text``."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    exact, patterns = _validate_allowlist(allowlist)

    found: set[SecretFinding] = set()
    path = ""
    new_line = 0
    has_hunk = False
    for index, raw in enumerate(diff_text.splitlines(), start=1):
        if raw.startswith("+++ "):
            path = _path_from_header(raw)
            has_hunk = False
            continue
        if raw.startswith("--- "):
            continue
        hunk = _HUNK_RE.match(raw)
        if hunk:
            new_line = int(hunk.group(1))
            has_hunk = True
            continue
        if raw.startswith("+"):
            line_no = new_line if has_hunk else index
            if has_hunk:
                new_line += 1
            content = raw[1:]
            if ALLOW_MARKER in content:
                continue
            for rule, regex in _RULES:
                for match in regex.finditer(content):
                    secret = match.group("secret")
                    if rule == "bearer-token" and _PLACEHOLDER_RE.match(secret):
                        continue
                    if _is_allowed(secret, exact, patterns):
                        continue
                    found.add(
                        SecretFinding(
                            path=path,
                            line=line_no,
                            column=match.start("secret") + 1,
                            rule=rule,
                            redacted=_redact(secret),
                        )
                    )
        elif raw.startswith(" ") and has_hunk:
            new_line += 1
    return sorted(found, key=lambda f: (f.path, f.line, f.column, f.rule))
