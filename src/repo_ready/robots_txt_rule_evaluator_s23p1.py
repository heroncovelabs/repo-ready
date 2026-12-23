"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

The behaviour follows RFC 9309 (Robots Exclusion Protocol):

Parsing (:func:`parse_robots_txt`)
    Lines are split on any line ending, a leading byte order mark is dropped
    and everything after ``#`` is a comment.  Each record is ``key: value``;
    keys are case-insensitive.  One or more consecutive ``user-agent`` lines
    open a group, and the ``allow`` / ``disallow`` lines that follow belong to
    it.  A ``user-agent`` line after a rule starts a new group.  Blank lines
    and other records (``sitemap``, ``crawl-delay``...) neither open nor close
    a group.  Parsing is lenient, as the RFC requires: lines without a colon,
    rules before the first ``user-agent``, ``user-agent`` lines with an empty
    value and rules whose value does not start with ``/`` or ``*`` are
    ignored.  An empty ``disallow`` therefore disallows nothing.

Group selection (:func:`rules_for`)
    The crawler's product token is compared case-insensitively with every
    group's user agents.  Rules of all matching groups are merged.  When no
    group matches, the ``*`` groups apply; when there are none, every path is
    allowed.

Matching (:func:`evaluate`, :func:`is_allowed`)
    A rule pattern matches a path prefix; ``*`` matches any run of
    characters and a trailing ``$`` anchors the pattern at the end of the
    path.  Matching is literal and case-sensitive.  The matching rule with
    the longest pattern wins; on a tie ``allow`` wins.  A path matched by no
    rule is allowed, and ``/robots.txt`` is always allowed.

API inputs are validated strictly: wrong types raise :class:`TypeError` and
malformed user agents or paths raise :class:`ValueError`.  Only the Python
standard library is used and all results are deterministic.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "Decision",
    "Group",
    "Rule",
    "evaluate",
    "is_allowed",
    "parse_robots_txt",
    "rules_for",
]

_PRODUCT_TOKEN = re.compile(r"[A-Za-z_-]+")
_ROBOTS_TXT_PATH = "/robots.txt"
_BOM = chr(0xFEFF)


@dataclass(frozen=True)
class Rule:
    """One ``allow`` or ``disallow`` line of a group."""

    allow: bool
    pattern: str

    def matches(self, path: str) -> bool:
        """Return whether ``pattern`` matches ``path``."""
        return _compile(self.pattern).match(path) is not None


@dataclass(frozen=True)
class Group:
    """User agents (lower-cased) sharing the same rules, in file order."""

    user_agents: tuple[str, ...]
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`evaluate`; ``rule`` is ``None`` if none matched."""

    allowed: bool
    rule: Rule | None


def _compile(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""), re.DOTALL)


def parse_robots_txt(text: str) -> tuple[Group, ...]:
    """Parse robots.txt ``text`` into its user-agent groups, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"robots.txt text must be a str, got {type(text).__name__}")

    groups: list[Group] = []
    agents: list[str] = []
    rules: list[Rule] = []
    collecting_agents = False

    for raw_line in text.removeprefix(_BOM).splitlines():
        line = raw_line.split("#", 1)[0]
        key, colon, value = line.partition(":")
        if not colon:
            continue
        key = key.strip().lower()
        value = value.strip()

        if key == "user-agent":
            if not value:
                continue
            if not collecting_agents:
                if agents:
                    groups.append(Group(tuple(agents), tuple(rules)))
                agents, rules = [], []
                collecting_agents = True
            agents.append(value.lower())
        elif key in ("allow", "disallow"):
            if not agents:
                continue
            collecting_agents = False
            if value.startswith(("/", "*")):
                rules.append(Rule(allow=key == "allow", pattern=value))

    if agents:
        groups.append(Group(tuple(agents), tuple(rules)))
    return tuple(groups)


def _validate_groups(groups: Sequence[Group]) -> None:
    if isinstance(groups, str) or not isinstance(groups, Sequence):
        raise TypeError("groups must be a sequence of Group objects")
    for group in groups:
        if not isinstance(group, Group):
            raise TypeError(f"groups must contain Group objects, got {type(group).__name__}")


def _validate_user_agent(user_agent: str) -> str:
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be a str, got {type(user_agent).__name__}")
    if not _PRODUCT_TOKEN.fullmatch(user_agent):
        raise ValueError(
            f"user_agent must be a product token of letters, '_' and '-', got {user_agent!r}"
        )
    return user_agent.lower()


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/', got {path!r}")
    if any(char.isspace() or not char.isprintable() for char in path):
        raise ValueError(f"path must not contain whitespace or control characters: {path!r}")


def rules_for(groups: Sequence[Group], user_agent: str) -> tuple[Rule, ...]:
    """Return the merged rules that apply to the crawler ``user_agent``."""
    _validate_groups(groups)
    token = _validate_user_agent(user_agent)
    for wanted in (token, "*"):
        matched = [group for group in groups if wanted in group.user_agents]
        if matched:
            return tuple(rule for group in matched for rule in group.rules)
    return ()


def evaluate(groups: Sequence[Group], user_agent: str, path: str) -> Decision:
    """Decide whether ``user_agent`` may fetch ``path`` and report the deciding rule."""
    rules = rules_for(groups, user_agent)
    _validate_path(path)
    if path == _ROBOTS_TXT_PATH:
        return Decision(allowed=True, rule=None)

    best: Rule | None = None
    for rule in rules:
        if not rule.matches(path):
            continue
        if (
            best is None
            or len(rule.pattern) > len(best.pattern)
            or (len(rule.pattern) == len(best.pattern) and rule.allow and not best.allow)
        ):
            best = rule
    return Decision(allowed=best is None or best.allow, rule=best)


def is_allowed(groups: Sequence[Group], user_agent: str, path: str) -> bool:
    """Return whether ``user_agent`` may fetch ``path``."""
    return evaluate(groups, user_agent, path).allowed
