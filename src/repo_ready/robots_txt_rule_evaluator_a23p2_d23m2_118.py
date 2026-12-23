"""Parse ``robots.txt`` files and evaluate ``Allow``/``Disallow`` rules.

``parse_robots_txt`` turns the file into ordered :class:`RobotsGroup` entries;
``evaluate_robots`` picks the groups for a crawler and applies *longest match
wins* to a URL path, following RFC 9309:

- consecutive ``User-agent`` lines share the rules that follow them;
- a crawler obeys every group naming its product token (case-insensitively),
  and the ``*`` groups only when no group names it;
- ``*`` matches any run of characters (``/`` included) and a final ``$``
  anchors the pattern to the end of the path;
- the matching rule with the most octets wins, and ``Allow`` wins a tie;
- a path is allowed when no rule matches, and ``/robots.txt`` always is.

Other directives (``Sitemap``, ``Crawl-delay``, ...), malformed lines, rules
before the first ``User-agent`` and empty rule values have no effect.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_ENCODABLE_RE = re.compile(r"%([0-9A-Fa-f]{2})|([^\x00-\x7f])")
_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)


@dataclass(frozen=True)
class RobotsRule:
    """One ``Allow`` or ``Disallow`` line; ``line`` is its 1-based line number."""

    line: int
    allow: bool
    pattern: str

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches URL ``path``.

        An empty pattern matches nothing.
        """
        return bool(self.pattern) and _matches(_normalize(self.pattern), _normalize(path))


@dataclass(frozen=True)
class RobotsGroup:
    """The user agents of one group and the rules that apply to them."""

    user_agents: tuple[str, ...]
    rules: tuple[RobotsRule, ...]


@dataclass(frozen=True)
class RobotsDecision:
    """Result of :func:`evaluate_robots`.

    ``rule`` is the winning rule, or ``None`` when the path is allowed by
    default.
    """

    allowed: bool
    rule: RobotsRule | None


def parse_robots_txt(content: str) -> tuple[RobotsGroup, ...]:
    """Parse ``robots.txt`` text into groups in file order.

    Comments and a leading byte order mark are removed, directive names are
    case-insensitive and values are kept verbatim.  Raises :class:`TypeError`
    when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError(f"content must be str, not {type(content).__name__}")

    groups: list[RobotsGroup] = []
    agents: list[str] = []
    rules: list[RobotsRule] = []
    in_rules = False
    lines = _LINE_BREAK_RE.split(content.removeprefix("\ufeff"))
    for number, raw in enumerate(lines, start=1):
        key, separator, value = raw.partition("#")[0].partition(":")
        if not separator:
            continue
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent" and value:
            if in_rules:
                groups.append(RobotsGroup(tuple(agents), tuple(rules)))
                agents, rules, in_rules = [], [], False
            agents.append(value)
        elif key in ("allow", "disallow") and agents:
            in_rules = True
            if value:
                rules.append(RobotsRule(number, key == "allow", value))
    if agents:
        groups.append(RobotsGroup(tuple(agents), tuple(rules)))
    return tuple(groups)


def rules_for(groups: Iterable[RobotsGroup], user_agent: str) -> tuple[RobotsRule, ...]:
    """Return the rules that apply to the product token ``user_agent``.

    Rules of all groups naming the token are combined in file order; without
    such a group the ``*`` groups are used.  Raises :class:`TypeError` for a
    non-string token and :class:`ValueError` for a blank one.
    """
    if not isinstance(user_agent, str):
        raise TypeError(f"user_agent must be str, not {type(user_agent).__name__}")
    if not user_agent.strip():
        raise ValueError("user_agent must not be blank")

    groups = tuple(groups)
    wanted = user_agent.casefold()
    selected = [g for g in groups if wanted in map(str.casefold, g.user_agents)]
    if not selected:
        selected = [g for g in groups if "*" in g.user_agents]
    return tuple(rule for group in selected for rule in group.rules)


def evaluate_robots(content: str, user_agent: str, path: str) -> RobotsDecision:
    """Decide whether ``user_agent`` may fetch ``path`` under ``content``.

    ``path`` is the URL path, with any query string, and must start with
    ``/``.  Percent-encoding is normalized on both sides before comparing.
    Among equally long winners of the same kind, the first in the file is
    reported.  Raises :class:`TypeError` for non-string arguments and
    :class:`ValueError` for a blank ``user_agent`` or a relative ``path``.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if not path.startswith("/"):
        raise ValueError(f"path must start with '/': {path!r}")

    rules = rules_for(parse_robots_txt(content), user_agent)
    if path == "/robots.txt":
        return RobotsDecision(True, None)
    winner = max(
        (rule for rule in rules if rule.matches(path)),
        key=lambda rule: (len(_normalize(rule.pattern)), rule.allow),
        default=None,
    )
    return RobotsDecision(winner is None or winner.allow, winner)


def _normalize(text: str) -> str:
    """Return ``text`` with canonical percent-encoding (RFC 9309 section 2.2.2)."""

    def replace(match: re.Match[str]) -> str:
        digits, char = match.groups()
        if char:
            return "".join(f"%{byte:02X}" for byte in char.encode("utf-8", "surrogatepass"))
        decoded = chr(int(digits, 16))
        return decoded if decoded in _UNRESERVED else f"%{digits.upper()}"

    return _ENCODABLE_RE.sub(replace, text)


def _matches(pattern: str, path: str) -> bool:
    # Leftmost search per literal segment avoids regex backtracking blow-ups.
    anchored = pattern.endswith("$")
    first, *rest = pattern.removesuffix("$").split("*")
    if not path.startswith(first):
        return False
    position = len(first)
    if not rest:
        return not anchored or position == len(path)
    *middle, last = rest
    for part in middle:
        found = path.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    if anchored:
        return path.endswith(last) and len(path) - len(last) >= position
    return path.find(last, position) >= 0
