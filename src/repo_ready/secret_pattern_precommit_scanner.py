"""Scan candidate file contents for secrets before they are committed.

``scanSecretPatterns(files, patterns)`` is a pure, offline, standard-library
scan.  ``files`` maps repository-relative paths to the contents about to be
committed (``str``, or ``bytes`` decoded as UTF-8 with replacement) and
``patterns`` maps rule names to the regular expressions to look for, either
as pattern strings or compiled :class:`re.Pattern` objects.  Nothing is read
from disk and no pattern is built in: callers inject every rule.

Each match becomes one :class:`SecretPatternFinding`.  The secret is the
named group ``secret`` when the pattern defines it, otherwise the first
capturing group, otherwise the whole match; a match whose secret is empty is
skipped.  Findings never carry the secret itself, only a redacted form that
keeps at most four leading characters (a quarter of the secret, rounded
down) followed by a fixed ``********`` mask, so the secret's length is not
revealed either.

Line and column numbers are 1-based and point at the start of the secret.
Paths are reported with ``/`` separators, identical findings are reported
once and findings are sorted by ``(path, line, column, rule, redacted)``, so
the output depends only on the arguments.

Errors
------
``TypeError`` for a non-mapping ``files`` or ``patterns``, a non-string path
or rule name, content that is neither ``str`` nor ``bytes`` and a pattern
that is neither a string nor a compiled pattern.  ``ValueError`` for a blank
path or rule name and a pattern string that does not compile.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["SecretPatternFinding", "scanSecretPatterns"]

_MASK = "*" * 8
_MAX_REVEALED = 4


@dataclass(frozen=True)
class SecretPatternFinding:
    """One secret-pattern match, located but never revealed."""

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


def scanSecretPatterns(
    files: Mapping[str, str | bytes],
    patterns: Mapping[str, str | re.Pattern[str]],
) -> list[SecretPatternFinding]:
    """Return sorted, redacted findings for every ``patterns`` match in ``files``.

    See the module docstring for how secrets are located and redacted.

    Raises:
        TypeError: an argument, path, rule name, content or pattern has the
            wrong type.
        ValueError: a path or rule name is blank, or a pattern does not compile.
    """
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping, got {type(files).__name__}")
    rules = _compile_rules(patterns)

    findings: set[SecretPatternFinding] = set()
    for raw_path, content in files.items():
        path = _normalize_path(raw_path)
        text = _decode(raw_path, content)
        line_starts = [0] + [match.end() for match in re.finditer("\n", text)]
        for rule, regex in rules:
            for match in regex.finditer(text):
                start, secret = _secret_span(match)
                if not secret:
                    continue
                line_index = bisect.bisect_right(line_starts, start) - 1
                findings.add(
                    SecretPatternFinding(
                        path=path,
                        line=line_index + 1,
                        column=start - line_starts[line_index] + 1,
                        rule=rule,
                        redacted=_redact(secret),
                    )
                )
    return sorted(
        findings,
        key=lambda item: (item.path, item.line, item.column, item.rule, item.redacted),
    )


def _compile_rules(
    patterns: Mapping[str, str | re.Pattern[str]],
) -> list[tuple[str, re.Pattern[str]]]:
    """Validate ``patterns`` and return ``(rule, regex)`` pairs sorted by rule."""
    if not isinstance(patterns, Mapping):
        raise TypeError(f"patterns must be a mapping, got {type(patterns).__name__}")
    rules: list[tuple[str, re.Pattern[str]]] = []
    for rule, pattern in patterns.items():
        if not isinstance(rule, str):
            raise TypeError(f"rule names must be strings, got {type(rule).__name__}")
        if not rule.strip():
            raise ValueError("rule names must not be blank")
        if isinstance(pattern, re.Pattern):
            if not isinstance(pattern.pattern, str):
                raise TypeError(f"pattern for rule {rule!r} must match text, not bytes")
            regex = pattern
        elif isinstance(pattern, str):
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid pattern for rule {rule!r}: {exc}") from exc
        else:
            raise TypeError(
                f"pattern for rule {rule!r} must be a string or compiled pattern, "
                f"got {type(pattern).__name__}"
            )
        rules.append((rule, regex))
    return sorted(rules, key=lambda item: item[0])


def _normalize_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"file paths must be strings, got {type(path).__name__}")
    normalized = path.strip().replace("\\", "/")
    if not normalized:
        raise ValueError("file paths must not be blank")
    return normalized


def _decode(path: str, content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, bytes):
        return content.decode("utf-8", "replace")
    raise TypeError(
        f"content for {path!r} must be str or bytes, got {type(content).__name__}"
    )


def _secret_span(match: re.Match[str]) -> tuple[int, str]:
    """Return the start offset and text of the secret inside ``match``."""
    if "secret" in match.re.groupindex:
        group: int | str = "secret"
    elif match.re.groups:
        group = 1
    else:
        group = 0
    secret = match.group(group)
    if secret is None:
        return match.start(), ""
    return match.start(group), secret


def _redact(secret: str) -> str:
    """Keep at most a quarter (and no more than four) leading characters."""
    revealed = min(_MAX_REVEALED, len(secret) // 4)
    return secret[:revealed] + _MASK
