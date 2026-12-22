"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

Pure standard library.  The behaviour follows RFC 9309 (Robots Exclusion
Protocol):

Parsing
-------
:func:`parse_robots_txt` splits the file into :class:`RobotsGroup` objects.
Lines are ``key: value`` pairs; ``#`` starts a comment and keys are
case-insensitive.  One or more consecutive ``user-agent`` lines open a group,
and the ``allow``/``disallow`` lines that follow belong to it until the next
``user-agent`` line after a rule.  Rules that appear before any ``user-agent``
line, lines without a ``:`` and unknown keys (``sitemap``, ``crawl-delay``,
...) are ignored, as a robots.txt parser must be lenient with file content.
An empty ``disallow`` value allows everything and is therefore dropped; an
empty ``allow`` value is dropped as well.

Evaluation
----------
:func:`evaluate` picks every group whose user-agent matches the crawler's
product token (case-insensitively) and merges their rules; when none matches,
the ``*`` groups are used instead, and when there is no ``*`` group either,
every path is allowed.  Paths are matched from their start; ``*`` in a rule
matches any sequence of characters and a trailing ``$`` anchors the rule at
the end of the path.  The matching rule with the longest path wins; on a tie,
``allow`` wins.  No matching rule means the path is allowed.

Invalid arguments raise rather than being guessed at: a non-string robots.txt,
user agent or path raises :class:`TypeError`; a user agent without a valid
product token (letters, ``_`` and ``-``) or a path not starting with ``/``
raises :class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

__all__ = [
    "RobotsDecision",
    "RobotsGroup",
    "RobotsRule",
    "evaluate",
    "is_allowed",
    "parse_robots_txt",
]

_PRODUCT_TOKEN = re.compile(r"[A-Za-z_-]+")
_WILDCARD_AGENT = "*"


@dataclass(frozen=True)
class RobotsRule:
    """One ``allow`` or ``disallow`` line; ``line`` is 1-based."""

    allow: bool
    path: str
    line: int

    def matches(self, path: str) -> bool:
        """Return whether this rule's pattern matches ``path`` from its start."""
        return _compile_pattern(self.path).match(path) is not None


@dataclass(frozen=True)
class RobotsGroup:
    """A group of rules shared by one or more user agents (lowercased)."""

    user_agents: Tuple[str, ...]
    rules: Tuple[RobotsRule, ...]


@dataclass(frozen=True)
class RobotsDecision:
    """The outcome of :func:`evaluate`; ``rule`` is ``None`` if nothing matched."""

    allowed: bool
    rule: Optional[RobotsRule]


def parse_robots_txt(text: str) -> Tuple[RobotsGroup, ...]:
    """Parse robots.txt ``text`` into its user-agent groups, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"robots.txt content must be a str, got {type(text).__name__}")

    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    in_rules = False

    def close_group() -> None:
        if agents:
            groups.append(RobotsGroup(tuple(agents), tuple(rules)))

    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if in_rules:
                close_group()
                agents, rules, in_rules = [], [], False
            if value:
                agents.append(value.lower())
        elif key in ("allow", "disallow"):
            if not agents:
                continue
            in_rules = True
            if value:
                rules.append(RobotsRule(allow=key == "allow", path=value, line=number))
    close_group()
    return tuple(groups)


def evaluate(
    robots: Union[str, Sequence[RobotsGroup]], user_agent: str, path: str
) -> RobotsDecision:
    """Decide whether ``user_agent`` may fetch ``path`` under ``robots``.

    ``robots`` is either robots.txt text or groups from :func:`parse_robots_txt`.
    """
    if isinstance(robots, str):
        groups = parse_robots_txt(robots)
    elif isinstance(robots, (list, tuple)):
        groups = tuple(robots)
    else:
        raise TypeError(
            f"robots must be robots.txt text or a sequence of RobotsGroup, got {type(robots).__name__}"
        )
    for group in groups:
        if not isinstance(group, RobotsGroup):
            raise TypeError(f"expected RobotsGroup, got {type(group).__name__}")
    token = _product_token(user_agent)
    _validate_path(path)

    best: Optional[RobotsRule] = None
    for rule in _rules_for(groups, token):
        if not rule.matches(path):
            continue
        if best is None or (len(rule.path), rule.allow) > (len(best.path), best.allow):
            best = rule
    return RobotsDecision(allowed=best is None or best.allow, rule=best)


def is_allowed(robots: Union[str, Sequence[RobotsGroup]], user_agent: str, path: str) -> bool:
    """Return whether ``user_agent`` may fetch ``path``; see :func:`evaluate`."""
    return evaluate(robots, user_agent, path).allowed


def _rules_for(groups: Iterable[RobotsGroup], token: str) -> Tuple[RobotsRule, ...]:
    groups = tuple(groups)
    for wanted in (token, _WILDCARD_AGENT):
        matched = [
            group
            for group in groups
            if any(_agent_token(agent) == wanted for agent in group.user_agents)
        ]
        if matched:
            return tuple(rule for group in matched for rule in group.rules)
    return ()


def _agent_token(agent: str) -> str:
    """Reduce a ``user-agent`` line value such as ``Googlebot/2.1`` to its token."""
    if agent.strip() == _WILDCARD_AGENT:
        return _WILDCARD_AGENT
    match = _PRODUCT_TOKEN.match(agent)
    return match.group(0).lower() if match else ""


def _product_token(user_agent: str) -> str:
    if not isinstance(user_agent, str):
        raise TypeError(f"user agent must be a str, got {type(user_agent).__name__}")
    token = re.split(r"[/\s]", user_agent.strip(), maxsplit=1)[0]
    if not _PRODUCT_TOKEN.fullmatch(token):
        raise ValueError(
            f"user agent {user_agent!r} must start with a product token of letters, '_' or '-'"
        )
    return token.lower()


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path {path!r} must start with '/'")


def _compile_pattern(pattern: str) -> "re.Pattern[str]":
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""))
