"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module is pure and standard-library only.  It offers:

* :func:`parse_cache_control` - case-insensitive parsing of request or
  response ``Cache-Control`` header values.  Age directives (``max-age``,
  ``s-maxage``, ``stale-while-revalidate``) that are missing, negative or not
  made of ASCII digits (optionally wrapped in double quotes) are recorded in
  :attr:`CacheControl.malformed` instead of raising.  Values above
  :data:`MAX_DELTA_SECONDS` (2**31) are clamped to that value (RFC 9111 1.2.2).
* :func:`parse_age_header` - the same rules for the ``Age`` header.
* :func:`freshness_lifetime` - the explicit freshness lifetime for a shared or
  private cache.  A shared cache uses ``s-maxage`` and never falls back to
  ``max-age`` when ``s-maxage`` is malformed; a private cache ignores
  ``s-maxage`` altogether.  A malformed value counts as a lifetime of zero, so
  the response is stale.
* :func:`current_age` - RFC 9111 4.2.3 current age calculation.
* :func:`decide_cache_action` - the decision engine returning one of
  :data:`STORE_FRESH`, :data:`REVALIDATE`, :data:`SERVE_STALE` or
  :data:`BYPASS`.

Heuristic freshness (no explicit lifetime) is not modelled: without an explicit
``max-age``/``s-maxage`` the lifetime is zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

#: Upper bound for delta-seconds values (RFC 9111 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DIGITS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Age fields hold ``None`` when the directive is absent or malformed; the
    names of malformed directives are listed in :attr:`malformed`.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action` with a short machine reason."""

    action: str
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
            continue
        if ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _parse_delta(raw: str | None) -> int | None:
    """Return a clamped delta-seconds value, or ``None`` if malformed.

    ``raw`` is the text after ``=``; ``None`` means no ``=`` was present.
    Accepted forms: ``60`` and ``"60"``.  Anything else (empty, negative,
    signed, fractional, non-digit text, extra quotes) is malformed.
    """
    if raw is None:
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_age_header(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when missing or malformed."""
    if value is None:
        return None
    return _parse_delta(value)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises on bad input."""
    if not value:
        return CacheControl()

    found: dict[str, int | None] = {}
    flags: dict[str, bool] = {name: False for name in _FLAG_DIRECTIVES}
    malformed: set[str] = set()

    for item in _split_directives(value):
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _AGE_DIRECTIVES:
            if not sep:
                malformed.add(name)
                continue
            parsed = _parse_delta(raw)
            if parsed is None:
                malformed.add(name)
            elif name in found and found[name] != parsed:
                # Conflicting duplicates cannot be trusted.
                malformed.add(name)
            elif name not in found:
                found[name] = parsed
        elif name in flags:
            # Flag directives ignore any argument (e.g. no-cache="Set-Cookie").
            flags[name] = True

    # Malformed directives carry no usable value.
    for name in malformed:
        found[name] = None

    return CacheControl(
        max_age=found.get("max-age"),
        s_maxage=found.get("s-maxage"),
        stale_while_revalidate=found.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (0 when none/stale).

    Shared caches use ``s-maxage`` when it is present; a malformed
    ``s-maxage`` yields 0 and does not fall back to ``max-age``.  Private
    caches ignore ``s-maxage`` entirely.  A malformed ``max-age`` yields 0.
    """
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """RFC 9111 4.2.3 current age in whole seconds (never negative).

    ``date_value`` is the epoch time from the ``Date`` header, if any.
    ``age_value`` is the parsed ``Age`` header (see :func:`parse_age_header`).
    """
    apparent_age = 0
    if date_value is not None:
        apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: int,
    age: int,
) -> CacheDecision:
    """Decide what a cache should do with a stored or incoming response.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. A ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or response -> ``revalidate``.
    4. Fresh (``age < lifetime``) -> ``store_fresh``.
    5. Stale but within ``stale-while-revalidate`` of the response -> ``serve_stale``.
    6. Otherwise -> ``revalidate``.
    """
    if request.no_store:
        return CacheDecision(BYPASS, "request-no-store")
    if response.no_store:
        return CacheDecision(BYPASS, "response-no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private-response-in-shared-cache")
    if request.no_cache:
        return CacheDecision(REVALIDATE, "request-no-cache")
    if response.no_cache:
        return CacheDecision(REVALIDATE, "response-no-cache")
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate or 0
    staleness = age - lifetime
    if swr > 0 and staleness <= swr:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")
