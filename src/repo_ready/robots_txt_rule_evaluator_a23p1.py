"""Parse robots.txt user-agent groups and evaluate Allow/Disallow rules.

Parsing follows RFC 9309 and is deliberately lenient about file content:

* Comments start at ``#`` and run to the end of the line.  Blank lines,
  lines without a ``:`` separator and unknown keys (``Sitemap``,
  ``Crawl-delay`` ...) are ignored.  Keys are case-insensitive.
* One or more consecutive ``User-agent`` lines open a group; the ``Allow``
  and ``Disallow`` lines that follow belong to it until the next
  ``User-agent`` line.  Rules that appear before any ``User-agent`` line are
  ignored, as are rules with an empty value.
* A ``User-agent`` value is reduced to its product token: the leading run of
  letters, ``-`` and ``_``, lower-cased (``Googlebot/2.1`` -> ``googlebot``).
  ``*`` is kept as the wildcard group.

Evaluation for a crawler and a URL path:

* Every group naming the crawler's product token (case-insensitively) is
  merged; if there is none, every ``*`` group is merged; if there is none
  either, the path is allowed.
* Rule patterns match from the start of the path.  ``*`` matches any run of
  characters and a trailing ``$`` anchors the pattern to the end of the path.
  Comparison is literal and case-sensitive.
* The matching rule with the longest pattern wins; on a tie ``Allow`` wins.
  With no matching rule the path is allowed.  ``/robots.txt`` itself is
  always allowed.

Invalid arguments raise :class:`TypeError` (wrong type) or
:class:`ValueError` (malformed crawler token or path).  Only the Python
standard library is used and all results are deterministic.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = [
    "Group",
    "Rule",
    "find_matching_rule",
    "is_allowed",
    "parse_robots_txt",
    "select_rules",
]

_PRODUCT_TOKEN = re.compile(r"[A-Za-z_-]+")
_ROBOTS_TXT_PATH = "/robots.txt"
_BOM = "\N{BYTE ORDER MARK}"


@dataclass(frozen=True)
class Rule:
    """A single ``Allow`` or ``Disallow`` line."""

    allow: bool
    pattern: str
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.allow, bool):
            raise TypeError("allow must be a bool")
        if not isinstance(self.pattern, str):
            raise TypeError("pattern must be a str")
        if not self.pattern:
            raise ValueError("pattern must not be empty")
        object.__setattr__(self, "_regex", _compile_pattern(self.pattern))

    def matches(self, path: str) -> bool:
        """Return whether this rule's pattern matches ``path``."""
        return self._regex.match(path) is not None


@dataclass(frozen=True)
class Group:
    """User-agent product tokens sharing one ordered list of rules."""

    user_agents: tuple[str, ...]
    rules: tuple[Rule, ...] = ()


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + (r"\Z" if anchored else ""), re.DOTALL)


def _normalize_user_agent(value: str) -> str:
    if value.startswith("*"):
        return "*"
    token = _PRODUCT_TOKEN.match(value)
    return token.group(0).lower() if token else ""


def parse_robots_txt(text: str) -> tuple[Group, ...]:
    """Parse robots.txt ``text`` into its user-agent groups, in file order."""
    if not isinstance(text, str):
        raise TypeError("robots.txt content must be a str")

    groups: list[Group] = []
    agents: list[str] = []
    rules: list[Rule] = []
    in_agent_lines = False

    for raw_line in text.removeprefix(_BOM).splitlines():
        line = raw_line.split("#", 1)[0]
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()

        if key == "user-agent":
            if not in_agent_lines and agents:
                groups.append(Group(tuple(agents), tuple(rules)))
                agents, rules = [], []
            agents.append(_normalize_user_agent(value))
            in_agent_lines = True
        elif key in ("allow", "disallow"):
            in_agent_lines = False
            if agents and value:
                rules.append(Rule(allow=key == "allow", pattern=value))

    if agents:
        groups.append(Group(tuple(agents), tuple(rules)))
    return tuple(groups)


def _validate_groups(groups: Sequence[Group]) -> None:
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise TypeError("groups must be a sequence of Group")
    if not all(isinstance(group, Group) for group in groups):
        raise TypeError("groups must be a sequence of Group")


def _validate_user_agent(user_agent: str) -> str:
    if not isinstance(user_agent, str):
        raise TypeError("user_agent must be a str")
    if not _PRODUCT_TOKEN.fullmatch(user_agent):
        raise ValueError(
            f"user_agent must be a product token of letters, '-' or '_': {user_agent!r}"
        )
    return user_agent.lower()


def _validate_path(path: str) -> None:
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")


def select_rules(groups: Sequence[Group], user_agent: str) -> tuple[Rule, ...]:
    """Return the merged rules that apply to the crawler ``user_agent``."""
    _validate_groups(groups)
    token = _validate_user_agent(user_agent)
    for wanted in (token, "*"):
        matched = [group for group in groups if wanted in group.user_agents]
        if matched:
            return tuple(rule for group in matched for rule in group.rules)
    return ()


def find_matching_rule(rules: Sequence[Rule], path: str) -> Rule | None:
    """Return the rule deciding ``path``: longest pattern, ``Allow`` on ties."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise TypeError("rules must be a sequence of Rule")
    if not all(isinstance(rule, Rule) for rule in rules):
        raise TypeError("rules must be a sequence of Rule")
    _validate_path(path)

    best: Rule | None = None
    for rule in rules:
        if not rule.matches(path):
            continue
        if best is None or (len(rule.pattern), rule.allow) > (
            len(best.pattern),
            best.allow,
        ):
            best = rule
    return best


def is_allowed(groups: Sequence[Group], user_agent: str, path: str) -> bool:
    """Return whether ``user_agent`` may fetch ``path`` under ``groups``."""
    rules = select_rules(groups, user_agent)
    _validate_path(path)
    if path == _ROBOTS_TXT_PATH:
        return True
    rule = find_matching_rule(rules, path)
    return rule is None or rule.allow
