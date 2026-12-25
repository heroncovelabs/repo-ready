"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`.  Directive names are case-insensitive.
Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be made only of ASCII digits, optionally wrapped in quotes.  Anything
else (missing value, negative, non-integer) is recorded in
:attr:`CacheControl.malformed` instead of raising.  Values above
:data:`DELTA_SECONDS_MAX` (2**31) are clamped to that bound, as RFC 9111
section 1.2.2 requires.

``freshness_lifetime`` implements RFC 9111 section 4.2.1 for shared and
private caches.  In a shared cache a valid ``s-maxage`` overrides
``max-age``, and a malformed ``s-maxage`` yields a lifetime of zero without
falling back to ``max-age``.  A private cache ignores ``s-maxage`` entirely.

``current_age`` implements RFC 9111 section 4.2.3 (apparent age, corrected
age value, resident time).  ``decide`` returns one of the actions in
:data:`ACTIONS`:

* ``bypass`` - the response must not be stored, e.g. ``no-store`` on either
  side, or ``private`` in a shared cache.
* ``store_fresh`` - the entry is fresh and can be served from the cache.
* ``serve_stale`` - the entry is stale, but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating.
* ``revalidate`` - the entry must be validated with the origin first.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "DELTA_SECONDS_MAX",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

DELTA_SECONDS_MAX = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "private", "public", "immutable")
_DIGITS_RE = re.compile(r"[0-9]+")


def parse_delta_seconds(text: str | None) -> int | None:
    """Return the delta-seconds value of ``text``, or ``None`` if malformed.

    ``text`` may be surrounded by double quotes.  Only ASCII digits are
    accepted, so ``""``, ``"-1"``, ``"1.5"``, ``"+3"`` and ``"abc"`` are all
    malformed.  Values above :data:`DELTA_SECONDS_MAX` are clamped to it.
    """
    if text is None:
        return None
    value = text.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    if len(value) > len(str(DELTA_SECONDS_MAX)):
        return DELTA_SECONDS_MAX
    return min(int(value), DELTA_SECONDS_MAX)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    A delta-seconds field is ``None`` when the directive is absent or
    malformed.  Malformed names are listed in :attr:`malformed`, which lets
    callers tell the two cases apart.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        """Return ``True`` if directive ``name`` was present but invalid."""
        return name.lower() in self.malformed


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in text:
        if in_quotes:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_quotes = False
        elif char == '"':
            in_quotes = True
            current.append(char)
        elif char == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one header value, or several header lines, into a :class:`CacheControl`.

    ``None`` and empty values give the defaults.  A delta-seconds directive
    that appears more than once with conflicting values is treated as
    malformed.  A flag directive that carries an argument, such as
    ``no-cache="Set-Cookie"``, is treated as set; this is the conservative
    reading.
    """
    if value is None:
        return CacheControl()
    if isinstance(value, str):
        lines: Iterable[str] = [value]
    else:
        lines = value

    delta_results: dict[str, list[int | None]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags = dict.fromkeys(_FLAG_DIRECTIVES, False)

    for line in lines:
        for token in _split_directives(line):
            token = token.strip()
            if not token:
                continue
            name, sep, raw = token.partition("=")
            name = name.strip().lower()
            if name in delta_results:
                delta_results[name].append(parse_delta_seconds(raw) if sep else None)
            elif name in flags:
                flags[name] = True

    values: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name, results in delta_results.items():
        if not results:
            values[name] = None
        elif len(set(results)) == 1 and results[0] is not None:
            values[name] = results[0]
        else:
            values[name] = None
            malformed.add(name)

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime of ``response`` in seconds (RFC 9111 4.2.1).

    A shared cache uses ``s-maxage`` when it is valid.  If ``s-maxage`` is
    malformed, the lifetime is ``0`` and ``max-age`` is not used.  A private
    cache ignores ``s-maxage``.  Without a usable directive the lifetime is
    ``0``: this module does not model ``Expires`` or heuristic freshness.
    """
    if shared:
        if response.is_malformed("s-maxage"):
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if response.is_malformed("max-age"):
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 4.2.3).

    All times are epoch seconds.  ``request_time`` defaults to
    ``response_time``, and a missing ``date`` is taken to equal
    ``response_time``.  A malformed ``Age`` header is ignored and counts as
    ``0``.  Negative results are clamped to ``0``.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = parse_delta_seconds(age_header) or 0

    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`."""

    action: str
    freshness_lifetime: int
    current_age: int


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: int,
) -> CacheDecision:
    """Choose the cache action for a stored response at ``current_age`` seconds.

    Precedence: ``no-store`` on the request or the response gives ``bypass``
    first.  In a shared cache, a ``private`` response is also bypassed.  A
    ``no-cache`` on either side gives ``revalidate``.  A fresh entry gives
    ``store_fresh``.  A stale entry gives ``serve_stale`` while it is inside
    its ``stale-while-revalidate`` window, and ``revalidate`` otherwise.  A
    request ``max-age`` (malformed counts as ``0``) limits freshness the same
    way; once it is exceeded, the entry is revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age)

    if request.no_store or response.no_store:
        return result(BYPASS)
    if shared and response.private:
        return result(BYPASS)
    if request.no_cache or response.no_cache:
        return result(REVALIDATE)

    if request.is_malformed("max-age"):
        request_limit: int | None = 0
    else:
        request_limit = request.max_age
    if request_limit is not None and current_age >= request_limit:
        return result(REVALIDATE)

    if current_age < lifetime:
        return result(STORE_FRESH)

    window = response.stale_while_revalidate or 0
    if window > 0 and current_age - lifetime <= window:
        return result(SERVE_STALE)
    return result(REVALIDATE)
