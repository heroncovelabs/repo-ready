"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

Pure standard library, following the matching model of RFC 9309:

- ``parse_robots_txt`` splits a robots.txt body into groups. One or more
  consecutive ``User-agent`` lines open a group; the ``Allow``/``Disallow``
  lines that follow belong to it until the next ``User-agent`` line after a
  rule. Comments (``#``), blank lines, unknown directives (``Sitemap``,
  ``Crawl-delay``, ...), lines without a colon and rules that appear before
  any ``User-agent`` line are ignored. Rules with an empty path match nothing
  and are dropped.
- ``select_rules`` picks the rules for a crawler: every group naming the
  crawler's product token (case-insensitive) is merged; if none does, the
  ``*`` groups are merged instead; otherwise no rules apply.
- ``find_matching_rule`` / ``is_allowed`` evaluate a URL path. Patterns
  support ``*`` (any run of characters) and a trailing ``$`` (end anchor).
  The matching rule with the longest pattern (in UTF-8 octets) wins; on a
  tie ``Allow`` wins. No matching rule, or the path ``/robots.txt``, means
  the path is allowed.

Non-string input raises ``TypeError``; a user agent without a valid product
token or a path that does not start with ``/`` raises ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

__all__ = [
    "RobotsGroup",
    "RobotsRule",
    "find_matching_rule",
    "is_allowed",
    "parse_robots_txt",
    "product_token",
    "select_rules",
]

_PRODUCT_TOKEN_RE = re.compile(r"[A-Za-z_-]+")


@dataclass(frozen=True)
class RobotsRule:
    """A single ``Allow`` (``allow=True``) or ``Disallow`` path pattern."""

    allow: bool
    pattern: str

    @property
    def specificity(self) -> int:
        """Length of the pattern in octets; longer patterns take precedence."""
        return len(self.pattern.encode("utf-8"))

    def matches(self, path: str) -> bool:
        """Return True when the pattern matches ``path`` from its start."""
        return _compile_pattern(self.pattern).match(path) is not None


@dataclass(frozen=True)
class RobotsGroup:
    """User-agent tokens (lower-cased) and the rules that apply to them."""

    user_agents: tuple[str, ...]
    rules: tuple[RobotsRule, ...]


@lru_cache(maxsize=1024)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""), re.DOTALL)


def product_token(user_agent: str) -> str:
    """Return the lower-cased product token of a user-agent string.

    ``"Googlebot/2.1 (+http://www.google.com/bot.html)"`` -> ``"googlebot"``.
    """
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be a str, got {type(user_agent).__name__}")
    match = _PRODUCT_TOKEN_RE.match(user_agent.strip())
    if match is None:
        raise ValueError(f"user_agent has no valid product token: {user_agent!r}")
    return match.group(0).lower()


def _group_token(value: str) -> str | None:
    if value == "*":
        return "*"
    match = _PRODUCT_TOKEN_RE.match(value)
    return match.group(0).lower() if match else None


def parse_robots_txt(text: str) -> tuple[RobotsGroup, ...]:
    """Parse a robots.txt body into user-agent groups, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"robots.txt content must be a str, got {type(text).__name__}")

    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    seen_rule = False

    def close_group() -> None:
        if agents:
            groups.append(RobotsGroup(tuple(agents), tuple(rules)))

    for raw_line in text.lstrip("\N{BYTE ORDER MARK}").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()

        if key == "user-agent":
            if seen_rule:
                close_group()
                agents, rules, seen_rule = [], [], False
            token = _group_token(value)
            if token is not None and token not in agents:
                agents.append(token)
        elif key in ("allow", "disallow"):
            if not agents:
                continue
            seen_rule = True
            if value:
                rules.append(RobotsRule(allow=key == "allow", pattern=value))

    close_group()
    return tuple(groups)


def select_rules(groups: Iterable[RobotsGroup], user_agent: str) -> tuple[RobotsRule, ...]:
    """Merge the rules of every group that applies to ``user_agent``."""
    token = product_token(user_agent)
    groups = tuple(groups)
    for candidate in (token, "*"):
        matched = [rule for group in groups if candidate in group.user_agents for rule in group.rules]
        if matched or any(candidate in group.user_agents for group in groups):
            return tuple(matched)
    return ()


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")


def find_matching_rule(
    groups: Iterable[RobotsGroup], user_agent: str, path: str
) -> RobotsRule | None:
    """Return the decisive rule for ``path``, or None when no rule matches."""
    _validate_path(path)
    best: RobotsRule | None = None
    for rule in select_rules(groups, user_agent):
        if not rule.matches(path):
            continue
        if best is None or (rule.specificity, rule.allow) > (best.specificity, best.allow):
            best = rule
    return best


def is_allowed(robots: str | Iterable[RobotsGroup], user_agent: str, path: str) -> bool:
    """Return True when ``user_agent`` may crawl ``path``.

    ``robots`` is either raw robots.txt content or groups returned by
    ``parse_robots_txt``.
    """
    groups = parse_robots_txt(robots) if isinstance(robots, str) else tuple(robots)
    _validate_path(path)
    product_token(user_agent)
    if path == "/robots.txt":
        return True
    rule = find_matching_rule(groups, user_agent, path)
    return rule is None or rule.allow
