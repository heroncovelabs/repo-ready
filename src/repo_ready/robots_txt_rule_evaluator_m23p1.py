"""Parse robots.txt groups and evaluate Allow/Disallow rules for a path.

Pure standard library, following RFC 9309 semantics:

- ``parse_robots_txt`` splits the file into groups. Consecutive
  ``user-agent`` lines share one group; a ``user-agent`` line that follows a
  rule starts a new group. Field names are case-insensitive, ``#`` starts a
  comment, and lines without ``:`` or with unknown fields (``sitemap``,
  ``crawl-delay``, ...) are ignored. Rules before the first ``user-agent``
  line belong to no group and are dropped. An empty ``disallow`` (or any rule
  value not starting with ``/`` or ``*``) matches nothing and is skipped.
- ``select_rules`` merges every group naming the crawler's product token
  (case-insensitive); if none match, the ``*`` groups are used instead.
- ``evaluate`` picks the matching rule with the longest pattern. On a tie
  ``allow`` wins. No matching rule means the path is allowed, and
  ``/robots.txt`` itself is always allowed.

Patterns support ``*`` (any run of characters) and a trailing ``$`` (end of
path). Matching is case-sensitive and anchored at the start of the path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "RobotsDecision",
    "RobotsGroup",
    "RobotsRule",
    "evaluate",
    "is_allowed",
    "parse_robots_txt",
    "rule_matches",
    "select_rules",
]

_PRODUCT_TOKEN_RE = re.compile(r"^[A-Za-z_-]+$")
_ROBOTS_TXT_PATH = "/robots.txt"


@dataclass(frozen=True)
class RobotsRule:
    """A single ``allow``/``disallow`` line."""

    allow: bool
    pattern: str


@dataclass(frozen=True)
class RobotsGroup:
    """User-agent names (lower-cased) and the rules that apply to them."""

    user_agents: tuple[str, ...]
    rules: tuple[RobotsRule, ...]


@dataclass(frozen=True)
class RobotsDecision:
    """Outcome of evaluating a path; ``rule`` is the winning rule, if any."""

    allowed: bool
    rule: RobotsRule | None


def parse_robots_txt(text: str) -> tuple[RobotsGroup, ...]:
    """Parse robots.txt content into groups in file order."""
    if not isinstance(text, str):
        raise TypeError(f"robots.txt content must be a str, got {type(text).__name__}")

    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    in_rules = False

    def flush() -> None:
        if agents:
            groups.append(RobotsGroup(tuple(agents), tuple(rules)))

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if in_rules:
                flush()
                agents, rules, in_rules = [], [], False
            if value:
                agents.append(value.lower())
        elif key in ("allow", "disallow"):
            if not agents:
                continue
            in_rules = True
            if value.startswith(("/", "*")):
                rules.append(RobotsRule(allow=key == "allow", pattern=value))
    flush()
    return tuple(groups)


def _product_token(user_agent: str) -> str:
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be a str, got {type(user_agent).__name__}")
    token = user_agent.strip().split("/", 1)[0]
    if not _PRODUCT_TOKEN_RE.match(token):
        raise ValueError(
            f"user_agent must start with a product token of letters, '_' or '-': {user_agent!r}"
        )
    return token.lower()


def select_rules(groups: tuple[RobotsGroup, ...], user_agent: str) -> tuple[RobotsRule, ...]:
    """Return the merged rules of the groups that apply to ``user_agent``."""
    token = _product_token(user_agent)
    for name in (token, "*"):
        matched = [group for group in groups if name in group.user_agents]
        if matched:
            return tuple(rule for group in matched for rule in group.rules)
    return ()


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""), re.DOTALL)


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")


def rule_matches(pattern: str, path: str) -> bool:
    """Return True when a robots.txt ``pattern`` matches ``path``."""
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a str, got {type(pattern).__name__}")
    _validate_path(path)
    return _compile_pattern(pattern).match(path) is not None


def evaluate(robots: str | tuple[RobotsGroup, ...], user_agent: str, path: str) -> RobotsDecision:
    """Decide whether ``user_agent`` may fetch ``path`` under ``robots``.

    ``robots`` is either raw robots.txt text or the result of
    ``parse_robots_txt``.
    """
    groups = parse_robots_txt(robots) if isinstance(robots, str) else robots
    if not isinstance(groups, tuple) or not all(isinstance(g, RobotsGroup) for g in groups):
        raise TypeError("robots must be robots.txt text or a tuple of RobotsGroup")
    rules = select_rules(groups, user_agent)
    _validate_path(path)
    if path == _ROBOTS_TXT_PATH:
        return RobotsDecision(allowed=True, rule=None)

    best: RobotsRule | None = None
    for rule in rules:
        if not rule_matches(rule.pattern, path):
            continue
        if best is None or (len(rule.pattern), rule.allow) > (len(best.pattern), best.allow):
            best = rule
    return RobotsDecision(allowed=best is None or best.allow, rule=best)


def is_allowed(robots: str | tuple[RobotsGroup, ...], user_agent: str, path: str) -> bool:
    """Shorthand for ``evaluate(...).allowed``."""
    return evaluate(robots, user_agent, path).allowed
