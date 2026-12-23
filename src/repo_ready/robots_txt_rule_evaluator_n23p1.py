"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

Matching follows the longest-match rule: among all rules of the selected group
whose pattern matches the path, the one with the longest pattern wins; on a tie
``Allow`` beats ``Disallow``.  Patterns support ``*`` (any characters) and a
trailing ``$`` (end of path).  An empty ``Disallow`` value matches nothing.
If no rule matches, the path is allowed.

Parsing is fail-closed: unknown directives, lines without ``:``, empty
user-agent values, and rules outside a group raise :class:`RobotsError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_KNOWN_OTHER = frozenset({"sitemap", "crawl-delay"})


class RobotsError(ValueError):
    """Raised for malformed robots.txt content or invalid arguments."""


@dataclass(frozen=True)
class Rule:
    allow: bool
    pattern: str


@dataclass(frozen=True)
class Group:
    agents: tuple[str, ...]
    rules: tuple[Rule, ...]


def parse_robots(text: str) -> tuple[Group, ...]:
    """Parse robots.txt text into user-agent groups, in file order."""
    if not isinstance(text, str):
        raise RobotsError("text must be a string")
    groups: list[Group] = []
    agents: list[str] = []
    rules: list[Rule] = []
    in_agents = False  # last meaningful line was a user-agent line

    def flush() -> None:
        if agents:
            groups.append(Group(tuple(agents), tuple(rules)))

    for lineno, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise RobotsError(f"line {lineno}: missing ':' separator")
        name, value = line.split(":", 1)
        name = name.strip().lower()
        value = value.strip()
        if name == "user-agent":
            if not value:
                raise RobotsError(f"line {lineno}: empty user-agent")
            if not in_agents:
                flush()
                agents, rules = [], []
            agents.append(value.lower())
            in_agents = True
        elif name in ("allow", "disallow"):
            if not agents:
                raise RobotsError(f"line {lineno}: rule outside a group")
            if value and not (value.startswith("/") or value.startswith("*")):
                raise RobotsError(f"line {lineno}: pattern must start with '/' or '*'")
            in_agents = False
            if value:
                rules.append(Rule(name == "allow", value))
        elif name in _KNOWN_OTHER:
            if name == "crawl-delay":
                try:
                    if float(value) < 0:
                        raise ValueError
                except ValueError:
                    raise RobotsError(f"line {lineno}: invalid crawl-delay") from None
            elif not value:
                raise RobotsError(f"line {lineno}: empty sitemap")
        else:
            raise RobotsError(f"line {lineno}: unknown directive {name!r}")
    flush()
    return tuple(groups)


def _compile(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + ("$" if anchored else ""), re.DOTALL)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return True if the robots pattern matches the start of ``path``."""
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise RobotsError("pattern and path must be strings")
    return _compile(pattern).match(path) is not None


def select_rules(groups: tuple[Group, ...], user_agent: str) -> tuple[Rule, ...]:
    """Return merged rules of the most specific matching group(s)."""
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise RobotsError("user_agent must be a non-empty string")
    ua = user_agent.strip().lower()
    best = -1
    for group in groups:
        for agent in group.agents:
            if agent != "*" and agent in ua:
                best = max(best, len(agent))
    if best < 0:
        chosen = [g for g in groups if "*" in g.agents]
    else:
        chosen = [g for g in groups if any(a != "*" and a in ua and len(a) == best for a in g.agents)]
    return tuple(rule for g in chosen for rule in g.rules)


def is_allowed(robots_text: str, user_agent: str, path: str) -> bool:
    """Evaluate whether ``user_agent`` may fetch ``path`` (longest match wins)."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise RobotsError("path must be a string starting with '/'")
    rules = select_rules(parse_robots(robots_text), user_agent)
    verdict = True
    best = -1
    for rule in rules:
        if pattern_matches(rule.pattern, path):
            length = len(rule.pattern)
            if length > best or (length == best and rule.allow):
                best = length
                verdict = rule.allow
    return verdict
