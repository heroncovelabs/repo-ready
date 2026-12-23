"""Parse ``robots.txt`` files and evaluate their Allow/Disallow rules.

``parse_robots_txt`` turns the file into ordered :class:`RobotsGroup` entries;
``evaluate`` picks the groups that apply to a crawler and resolves a path with
*longest match wins* precedence, following RFC 9309:

- consecutive ``User-agent`` lines share the rules that follow them;
- user agents are compared case-insensitively, all groups naming the crawler
  are combined, and ``*`` groups apply only when no group names it;
- rule patterns match from the start of the path, ``*`` matches any run of
  characters (including ``/``) and a final ``$`` anchors the end of the path;
- the matching rule with the longest pattern wins, ``Allow`` wins a tie, and a
  path that no rule matches is allowed.

Patterns and paths are compared literally and case-sensitively; no percent
encoding or decoding is applied.  As crawlers are expected to be lenient,
unrecognised or malformed lines, and rules before the first ``User-agent``, are
ignored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_DIRECTIVES = ("allow", "disallow")


@dataclass(frozen=True)
class RobotsRule:
    """One ``Allow`` or ``Disallow`` line; ``line`` is its 1-based line number."""

    line: int
    allow: bool
    pattern: str

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches ``path``.

        An empty pattern matches nothing.
        """
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class RobotsGroup:
    """The user agents (as written) and the rules that apply to them."""

    user_agents: tuple[str, ...]
    rules: tuple[RobotsRule, ...]


@dataclass(frozen=True)
class RobotsDecision:
    """Outcome of :func:`evaluate`; ``rule`` is ``None`` when nothing matched."""

    allowed: bool
    rule: RobotsRule | None


def parse_robots_txt(content: str) -> tuple[RobotsGroup, ...]:
    """Parse ``robots.txt`` text into groups in file order.

    Directive names are case-insensitive, ``#`` starts a comment and a leading
    byte order mark is skipped.  Blank lines and other directives (such as
    ``Sitemap``) do not end a group.

    Raises:
        TypeError: if ``content`` is not a ``str``.
    """
    if not isinstance(content, str):
        raise TypeError(f"content must be str, not {type(content).__name__}")

    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    lines = _NEWLINE_RE.split(content.removeprefix("\ufeff"))
    for number, raw in enumerate(lines, start=1):
        key, separator, value = raw.partition("#")[0].partition(":")
        if not separator:
            continue
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent" and value:
            if rules:
                groups.append(RobotsGroup(tuple(agents), tuple(rules)))
                agents, rules = [], []
            agents.append(value)
        elif key in _DIRECTIVES and agents:
            rules.append(RobotsRule(number, key == "allow", value))
    if agents:
        groups.append(RobotsGroup(tuple(agents), tuple(rules)))
    return tuple(groups)


def rules_for(groups: Iterable[RobotsGroup], user_agent: str) -> tuple[RobotsRule, ...]:
    """Return the rules that apply to ``user_agent``, in file order.

    ``user_agent`` is the crawler's product token, e.g. ``"ExampleBot"``.

    Raises:
        TypeError: if ``user_agent`` is not a ``str``.
        ValueError: if ``user_agent`` is empty or only whitespace.
    """
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be str, not {type(user_agent).__name__}")
    if not user_agent.strip():
        raise ValueError("user_agent must not be empty")

    groups = tuple(groups)
    for wanted in (user_agent.lower(), "*"):
        selected = [g for g in groups if wanted in (a.lower() for a in g.user_agents)]
        if selected:
            return tuple(rule for group in selected for rule in group.rules)
    return ()


def evaluate(groups: Iterable[RobotsGroup], user_agent: str, path: str) -> RobotsDecision:
    """Decide whether ``user_agent`` may fetch ``path``.

    ``path`` is the URL path, with its query string if any.  Among equally long
    matching rules of the same kind, the earliest line is reported.

    Raises:
        TypeError: if ``user_agent`` or ``path`` is not a ``str``.
        ValueError: if ``user_agent`` is blank or ``path`` does not start
            with ``/``.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")

    matching = [rule for rule in rules_for(groups, user_agent) if rule.matches(path)]
    if not matching:
        return RobotsDecision(True, None)
    # max() keeps the first of equal keys, i.e. the earliest line.
    winner = max(matching, key=lambda rule: (len(rule.pattern), rule.allow))
    return RobotsDecision(winner.allow, winner)


def _matches(pattern: str, path: str) -> bool:
    # Greedy left-to-right search; avoids the backtracking blow-up of a regex.
    if not pattern:
        return False
    anchored = pattern.endswith("$")
    first, *rest = pattern.removesuffix("$").split("*")
    if not path.startswith(first):
        return False
    if not rest:
        return not anchored or path == first
    position = len(first)
    last = rest.pop()
    for piece in rest:
        found = path.find(piece, position)
        if found < 0:
            return False
        position = found + len(piece)
    if anchored:
        return path.endswith(last) and len(path) - len(last) >= position
    return path.find(last, position) >= 0
