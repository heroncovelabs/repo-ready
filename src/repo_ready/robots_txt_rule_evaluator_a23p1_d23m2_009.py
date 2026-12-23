"""Parse ``robots.txt`` user-agent groups and evaluate Allow/Disallow rules.

``parse_robots_txt`` turns the file into ordered :class:`RobotsGroup` entries
following RFC 9309:

- consecutive ``user-agent`` lines open one group; the ``allow`` and
  ``disallow`` lines after them belong to it until the next ``user-agent``
  line that follows a rule;
- rules before the first ``user-agent`` line, unknown directives (such as
  ``sitemap`` or ``crawl-delay``), lines without a ``:`` and empty rule values
  are ignored, as are ``#`` comments and blank lines;
- directive names are case-insensitive.

``is_allowed`` selects every group naming the crawler's product token
(case-insensitively), falling back to the ``*`` groups, and merges their
rules.  The matching rule with the longest pattern wins; on a tie ``allow``
wins.  Patterns support ``*`` (any sequence of characters) and a trailing
``$`` (end of path).  When no rule matches, or no group applies, access is
allowed, and ``/robots.txt`` itself is always allowed.

Invalid arguments raise :class:`TypeError` (wrong type) or
:class:`ValueError` (malformed product token or path).
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote

_BOM = chr(0xFEFF)
_PRODUCT_TOKEN_RE = re.compile(r"^[A-Za-z_-]+$")
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_SAFE_CHARS = string.punctuation
_ROBOTS_PATH = "/robots.txt"


@dataclass(frozen=True)
class RobotsRule:
    """One ``allow``/``disallow`` line; ``line`` is its 1-based line number."""

    line: int
    allow: bool
    pattern: str

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches URL ``path``."""
        return _pattern_regex(self.pattern).match(_normalize(path)) is not None


@dataclass(frozen=True)
class RobotsGroup:
    """A group of rules shared by the listed (lower-cased) user agents."""

    user_agents: tuple[str, ...]
    rules: tuple[RobotsRule, ...]


def parse_robots_txt(content: str) -> tuple[RobotsGroup, ...]:
    """Parse ``robots.txt`` ``content`` into its user-agent groups, in order."""
    if not isinstance(content, str):
        raise TypeError(f"content must be a str, got {type(content).__name__}")
    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    for number, raw in enumerate(content.removeprefix(_BOM).splitlines(), start=1):
        key, sep, value = raw.split("#", 1)[0].partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()
        if key == "user-agent":
            if rules:
                groups.append(RobotsGroup(tuple(agents), tuple(rules)))
                agents, rules = [], []
            if value:
                agents.append(_agent_token(value))
        elif key in ("allow", "disallow") and agents and value:
            rules.append(RobotsRule(number, key == "allow", _normalize(value)))
    if agents:
        groups.append(RobotsGroup(tuple(agents), tuple(rules)))
    return tuple(groups)


def select_rules(groups: tuple[RobotsGroup, ...], user_agent: str) -> tuple[RobotsRule, ...]:
    """Return the merged rules of the groups that apply to ``user_agent``.

    Groups naming the product token take precedence over ``*`` groups; an
    empty tuple means no group applies or the applicable groups have no rules.
    """
    token = _validate_user_agent(user_agent)
    for wanted in (token, "*"):
        matched = [group for group in groups if wanted in group.user_agents]
        if matched:
            return tuple(rule for group in matched for rule in group.rules)
    return ()


def find_matching_rule(
    groups: tuple[RobotsGroup, ...], user_agent: str, path: str
) -> RobotsRule | None:
    """Return the rule deciding access to ``path``, or ``None`` if none matches.

    The longest matching pattern wins; on equal length ``allow`` beats
    ``disallow``, and otherwise the earliest rule is returned.
    """
    _validate_path(path)
    best: RobotsRule | None = None
    for rule in select_rules(groups, user_agent):
        if not rule.matches(path):
            continue
        if best is None or (len(rule.pattern), rule.allow) > (len(best.pattern), best.allow):
            best = rule
    return best


def is_allowed(groups: tuple[RobotsGroup, ...], user_agent: str, path: str) -> bool:
    """Return ``True`` when ``user_agent`` may crawl ``path``."""
    rule = find_matching_rule(groups, user_agent, path)
    is_robots_file = path.split("?", 1)[0] == _ROBOTS_PATH
    return is_robots_file or rule is None or rule.allow


def _agent_token(value: str) -> str:
    """Return the lower-cased product token of a ``user-agent`` value."""
    return re.split(r"[/\s]", value, maxsplit=1)[0].lower()


def _validate_user_agent(user_agent: str) -> str:
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be a str, got {type(user_agent).__name__}")
    if not _PRODUCT_TOKEN_RE.match(user_agent):
        raise ValueError(
            f"user_agent must be a product token of letters, '_' or '-': {user_agent!r}"
        )
    return user_agent.lower()


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")


def _normalize(text: str) -> str:
    """Percent-encode non-ASCII and whitespace and upper-case escape hex digits."""
    encoded = quote(text, safe=_SAFE_CHARS)
    return _PERCENT_ESCAPE_RE.sub(lambda match: match.group(0).upper(), encoded)


@lru_cache(maxsize=256)
def _pattern_regex(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""), re.DOTALL)
