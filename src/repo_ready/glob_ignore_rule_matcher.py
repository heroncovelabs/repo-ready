"""Deterministic .gitignore-style rule matching against POSIX relative paths."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


class IgnoreRuleError(ValueError):
    """Raised for malformed rules or invalid paths."""


@dataclass(frozen=True)
class IgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool
    regex: str

    def matches(self, path: str, is_dir: bool = False) -> bool:
        """Return True if this rule's pattern matches the (validated) path."""
        if self.dir_only and not is_dir:
            return False
        return re.fullmatch(self.regex, path) is not None


def _translate_class(body: str, source: str) -> str:
    negate = False
    if body[:1] in ("!", "^"):
        negate = True
        body = body[1:]
    if not body:
        raise IgnoreRuleError(f"empty character class in rule: {source!r}")
    out = []
    for ch in body:
        out.append("\\" + ch if ch in "\\^[" else ch)
    text = "".join(out)
    return "[^/" + text + "]" if negate else "[" + text + "]"


def _translate(glob: str, source: str) -> str:
    segments = glob.split("/")
    parts = []
    last = len(segments) - 1
    for idx, seg in enumerate(segments):
        if seg == "":
            raise IgnoreRuleError(f"empty path segment in rule: {source!r}")
        if seg == "**":
            if idx == last:
                parts.append(".+" if idx > 0 else ".*")
            else:
                parts.append("(?:[^/]+/)*")
            continue
        regex = []
        i = 0
        while i < len(seg):
            ch = seg[i]
            if ch == "\\":
                if i + 1 >= len(seg):
                    raise IgnoreRuleError(f"trailing backslash in rule: {source!r}")
                regex.append(re.escape(seg[i + 1]))
                i += 2
            elif ch == "*":
                while i < len(seg) and seg[i] == "*":
                    i += 1
                regex.append("[^/]*")
            elif ch == "?":
                regex.append("[^/]")
                i += 1
            elif ch == "[":
                j = i + 1
                if j < len(seg) and seg[j] in "!^":
                    j += 1
                if j < len(seg) and seg[j] == "]":
                    j += 1
                end = seg.find("]", j)
                if end == -1:
                    raise IgnoreRuleError(f"unclosed character class in rule: {source!r}")
                regex.append(_translate_class(seg[i + 1:end], source))
                i = end + 1
            else:
                regex.append(re.escape(ch))
                i += 1
        parts.append("".join(regex))
        if idx != last:
            parts.append("/")
    return "".join(parts)


def parse_rule(line: str) -> Optional[IgnoreRule]:
    """Parse one ignore line. Returns None for blank lines and comments."""
    if not isinstance(line, str):
        raise IgnoreRuleError("rule must be a string")
    if "\x00" in line or "\n" in line or "\r" in line:
        raise IgnoreRuleError(f"rule contains control characters: {line!r}")
    text = line
    # strip trailing unescaped spaces
    while text.endswith(" ") and not text.endswith("\\ "):
        text = text[:-1]
    if not text or text.startswith("#"):
        return None
    negated = False
    if text.startswith("!"):
        negated = True
        text = text[1:]
    body = text
    dir_only = body.endswith("/")
    if dir_only:
        body = body[:-1]
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    if not body:
        raise IgnoreRuleError(f"rule has no pattern: {line!r}")
    core = _translate(body, line)
    regex = core if anchored else "(?:[^/]+/)*" + core
    try:
        re.compile(regex)
    except re.error as exc:
        raise IgnoreRuleError(f"invalid rule {line!r}: {exc}") from exc
    return IgnoreRule(text if not negated else "!" + text, negated, dir_only, anchored, regex)


def parse_rules(lines: Iterable[str]) -> Tuple[IgnoreRule, ...]:
    """Parse many lines, skipping blanks and comments, preserving order."""
    if isinstance(lines, (str, bytes)):
        raise IgnoreRuleError("lines must be an iterable of strings, not a single string")
    rules = []
    for line in lines:
        rule = parse_rule(line)
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def _validate_path(path: str) -> Tuple[str, ...]:
    if not isinstance(path, str):
        raise IgnoreRuleError("path must be a string")
    if not path:
        raise IgnoreRuleError("path must not be empty")
    if "\\" in path or "\x00" in path:
        raise IgnoreRuleError(f"path must be POSIX relative: {path!r}")
    if path.startswith("/"):
        raise IgnoreRuleError(f"path must be relative: {path!r}")
    parts = tuple(path.split("/"))
    for part in parts:
        if part in ("", ".", ".."):
            raise IgnoreRuleError(f"path has invalid segment: {path!r}")
    return parts


def _last_match(rules: Tuple[IgnoreRule, ...], path: str, is_dir: bool) -> bool:
    ignored = False
    for rule in rules:
        if rule.matches(path, is_dir):
            ignored = not rule.negated
    return ignored


def is_ignored(path: str, rules: Iterable[IgnoreRule], is_dir: bool = False) -> bool:
    """Return whether path is ignored. Last matching rule wins; a file under
    an ignored directory stays ignored (it cannot be re-included)."""
    parts = _validate_path(path)
    if not isinstance(is_dir, bool):
        raise IgnoreRuleError("is_dir must be a bool")
    rule_tuple = tuple(rules)
    for r in rule_tuple:
        if not isinstance(r, IgnoreRule):
            raise IgnoreRuleError("rules must be IgnoreRule instances")
    for n in range(1, len(parts)):
        if _last_match(rule_tuple, "/".join(parts[:n]), True):
            return True
    return _last_match(rule_tuple, path, is_dir)


def filter_ignored(
    paths: Iterable[str], rules: Iterable[IgnoreRule], dirs: Iterable[str] = ()
) -> Tuple[str, ...]:
    """Return sorted, de-duplicated paths that are ignored.

    Paths listed in ``dirs`` are treated as directories.
    """
    rule_tuple = tuple(rules)
    dir_set = set(dirs)
    return tuple(sorted({p for p in paths if is_ignored(p, rule_tuple, p in dir_set)}))
