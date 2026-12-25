"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into an
immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must consist only of ASCII digits; negative,
non-integer or otherwise malformed values are recorded in
:attr:`CacheControl.malformed` and ignored instead of raising.  When a
delta directive appears more than once the smallest value wins, which is the
conservative choice for freshness.

``freshness_lifetime`` picks the lifetime for a shared or a private cache
(``s-maxage`` only applies to shared caches).  ``compute_current_age``
implements the age calculation of RFC 9111 section 4.2.3.
``decide_cache_action`` returns one of :data:`ACTIONS`:

* ``bypass`` - the response must not be stored or served from the cache;
* ``store_fresh`` - the response is fresh and may be stored and served;
* ``serve_stale`` - the response is stale but inside its
  ``stale-while-revalidate`` window;
* ``revalidate`` - the cache must validate with the origin before use.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple, Union

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "compute_current_age",
    "decide_cache_action",
    "evaluate_response",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "private", "public", "immutable"})

_DELTA_RE = re.compile(r"[0-9]+")
# Comma-separated tokens; commas inside quoted-string arguments are kept.
_TOKEN_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")+')


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: Tuple[str, ...] = ()


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return re.sub(r"\\(.)", r"\1", text[1:-1])
    return text


def _parse_delta(text: str) -> Optional[int]:
    """Return the integer for a delta-seconds string, or ``None`` if invalid."""
    if _DELTA_RE.fullmatch(text):
        return int(text)
    return None


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string yields an empty :class:`CacheControl`.
    Malformed delta directives are listed in ``malformed`` and ignored.
    Unknown directives are ignored, as RFC 9111 section 5.2.3 requires.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    deltas: dict = {}
    flags: set = set()
    malformed: list = []
    for token in _TOKEN_RE.findall(header):
        token = token.strip()
        if not token:
            continue
        name, sep, raw = token.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            value = _parse_delta(_unquote(raw.strip())) if sep else None
            if value is None:
                malformed.append(token)
                continue
            deltas[name] = min(value, deltas.get(name, value))
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif not name:
            malformed.append(token)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> Optional[int]:
    """Return the freshness lifetime in seconds, or ``None`` if not explicit.

    Shared caches use ``s-maxage`` when present, overriding ``max-age``.
    Private caches ignore ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age


def _age_seconds(value: Union[int, str, None]) -> float:
    """Convert an ``Age`` value to seconds; invalid values count as 0."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int):
        return float(value) if value >= 0 else 0.0
    if isinstance(value, str):
        parsed = _parse_delta(value.strip())
        return float(parsed) if parsed is not None else 0.0
    return 0.0


def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age_value: Union[int, str, None] = None,
) -> float:
    """Compute the current age of a stored response (RFC 9111 section 4.2.3).

    All times are epoch seconds.  ``date`` is the origin ``Date`` header,
    ``age_value`` the ``Age`` header.  Invalid or negative ``Age`` values are
    treated as 0, and negative time differences are clamped to 0.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = _age_seconds(age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: Optional[CacheControl],
    response: Optional[CacheControl],
    *,
    shared: bool,
    current_age: float,
) -> str:
    """Decide what a cache should do with a stored or incoming response.

    Rules, in order:

    1. ``no-store`` on the request or the response wins: ``bypass``.
    2. A ``private`` response is not stored by a shared cache: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. A request ``max-age`` that the current age has reached: ``revalidate``.
    5. Age below the freshness lifetime: ``store_fresh``.
    6. Age within ``stale-while-revalidate`` after the lifetime: ``serve_stale``.
    7. Otherwise ``revalidate``.  No explicit lifetime also means stale.
    """
    request = request or CacheControl()
    response = response or CacheControl()

    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if request.max_age is not None and current_age >= request.max_age:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if lifetime is None:
        return REVALIDATE
    if current_age < lifetime:
        return STORE_FRESH
    stale_window = response.stale_while_revalidate or 0
    if stale_window and current_age < lifetime + stale_window:
        return SERVE_STALE
    return REVALIDATE


def evaluate_response(
    request_header: Optional[str],
    response_header: Optional[str],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age_value: Union[int, str, None] = None,
) -> str:
    """Parse both headers, compute the current age and return the action."""
    current_age = compute_current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_value=age_value,
    )
    return decide_cache_action(
        parse_cache_control(request_header),
        parse_cache_control(response_header),
        shared=shared,
        current_age=current_age,
    )
