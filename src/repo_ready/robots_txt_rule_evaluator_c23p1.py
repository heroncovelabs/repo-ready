"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

Matching follows RFC 9309: the longest matching pattern wins, ``Allow`` wins a
tie, ``*`` matches any characters and a trailing ``$`` anchors the end. The
most specific user-agent group applies (falling back to ``*``). Input is
validated fail-closed: unknown directives, malformed lines and bad patterns
raise :class:`RobotsTxtError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


class RobotsTxtError(ValueError):
    """Raised for malformed robots.txt content or invalid arguments."""


@dataclass(frozen=True)
class Rule:
    """One Allow/Disallow rule; ``line`` is its 1-based line number."""

    allow: bool
    pattern: str
    line: int


@dataclass(frozen=True)
class Group:
    """User agents (lower-cased) sharing a rule list."""

    agents: tuple[str, ...]
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class RobotsTxt:
    groups: tuple[Group, ...]
    sitemaps: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: Rule | None


_AGENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$|^\*$")


def parse_robots_txt(text: str) -> RobotsTxt:
    """Parse robots.txt text into groups; raise RobotsTxtError if malformed."""
    if not isinstance(text, str):
        raise RobotsTxtError("text must be a string")
    groups: list[tuple[list[str], list[Rule]]] = []
    sitemaps: list[str] = []
    in_agents = False
    for number, raw in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise RobotsTxtError(f"line {number}: expected 'directive: value'")
        key = key.strip().lower()
        value = value.strip()
        if key == "user-agent":
            if not _AGENT_RE.match(value):
                raise RobotsTxtError(f"line {number}: invalid user-agent {value!r}")
            if not in_agents:
                groups.append(([], []))
            groups[-1][0].append(value.lower())
            in_agents = True
        elif key in ("allow", "disallow"):
            if not groups:
                raise RobotsTxtError(f"line {number}: rule before any user-agent")
            in_agents = False
            if value:
                _check_pattern(value, number)
                groups[-1][1].append(Rule(key == "allow", value, number))
        elif key == "crawl-delay":
            if not groups:
                raise RobotsTxtError(f"line {number}: directive before any user-agent")
            in_agents = False
            if not re.fullmatch(r"\d+(?:\.\d+)?", value):
                raise RobotsTxtError(f"line {number}: invalid crawl-delay {value!r}")
        elif key == "sitemap":
            if not value:
                raise RobotsTxtError(f"line {number}: empty sitemap")
            sitemaps.append(value)
        else:
            raise RobotsTxtError(f"line {number}: unknown directive {key!r}")
    return RobotsTxt(
        tuple(Group(tuple(a), tuple(r)) for a, r in groups), tuple(sitemaps)
    )


def _check_pattern(pattern: str, number: int) -> None:
    if pattern[0] not in "/*":
        raise RobotsTxtError(f"line {number}: pattern must start with '/' or '*'")
    if any(c.isspace() for c in pattern):
        raise RobotsTxtError(f"line {number}: whitespace in pattern")


def pattern_matches(pattern: str, path: str) -> bool:
    """Return True if a robots.txt pattern matches the path."""
    if not isinstance(pattern, str) or not pattern:
        raise RobotsTxtError("pattern must be a non-empty string")
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(p) for p in body.split("*"))
    return re.match(regex + ("$" if anchored else ""), path, re.DOTALL) is not None


def _select_rules(robots: RobotsTxt, user_agent: str) -> list[Rule]:
    ua = user_agent.lower()
    best = -1
    for group in robots.groups:
        for agent in group.agents:
            if agent != "*" and agent in ua:
                best = max(best, len(agent))
    if best < 0:
        wanted = "*"
    else:
        wanted = ""
    rules: list[Rule] = []
    for group in robots.groups:
        for agent in group.agents:
            if (wanted == "*" and agent == "*") or (
                wanted == "" and agent != "*" and agent in ua and len(agent) == best
            ):
                rules.extend(group.rules)
                break
    return rules


def evaluate(robots: RobotsTxt, user_agent: str, path: str) -> Decision:
    """Decide whether ``user_agent`` may fetch ``path`` (longest match wins)."""
    if not isinstance(robots, RobotsTxt):
        raise RobotsTxtError("robots must be a RobotsTxt")
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise RobotsTxtError("user_agent must be a non-empty string")
    if not isinstance(path, str) or not path.startswith("/"):
        raise RobotsTxtError("path must be a string starting with '/'")
    winner: Rule | None = None
    for rule in _select_rules(robots, user_agent):
        if not pattern_matches(rule.pattern, path):
            continue
        if (
            winner is None
            or len(rule.pattern) > len(winner.pattern)
            or (len(rule.pattern) == len(winner.pattern) and rule.allow and not winner.allow)
        ):
            winner = rule
    return Decision(True if winner is None else winner.allow, winner)


def is_allowed(text: str, user_agent: str, path: str) -> bool:
    """Parse ``text`` and return whether the path is allowed."""
    return evaluate(parse_robots_txt(text), user_agent, path).allowed
