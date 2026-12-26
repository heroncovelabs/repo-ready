"""Parse RFC 9111 ``Cache-Control`` directives and decide how a cache must act.

Pure standard library.  :func:`parse_cache_control` turns a header value into a
frozen :class:`CacheControl`; :func:`freshness_lifetime` and :func:`current_age`
compute the numbers of RFC 9111 sections 4.2.2 and 4.2.3; :func:`decide`
returns a :class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`.

Conventions
-----------
- Directive names are matched case-insensitively.
- Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
  ``stale-if-error``, ``min-fresh``) must be ASCII digits.  A negative,
  non-integer or missing value is never raised: the directive is recorded in
  :attr:`CacheControl.invalid` and its value is ``None``.  An invalid
  ``max-age`` (or ``s-maxage`` for a shared cache) makes the response stale,
  as RFC 9111 section 4.2.1 requires.
- Times are integer epoch seconds.  ``None`` means "not supplied".
- Actions: ``store_fresh`` (serve and keep the fresh response), ``revalidate``
  (send a conditional request), ``serve_stale`` (serve a stale response while
  revalidating in the background) and ``bypass`` (neither store nor serve).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
#: Decision actions, in documentation order.
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_NAMES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error", "min-fresh"}
)
_FLAG_NAMES = frozenset(
    {
        "no-cache",
        "no-store",
        "no-transform",
        "must-revalidate",
        "proxy-revalidate",
        "public",
        "private",
        "immutable",
        "only-if-cached",
    }
)
_DIGITS_RE = re.compile(r"[0-9]+")
_PIECE_RE = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,"])+')


@dataclass(frozen=True)
class CacheControl:
    """Directives found in one ``Cache-Control`` header.

    Delta-seconds fields are ``None`` when absent or invalid; flags are
    ``True`` only when present.  ``invalid`` holds the names of directives
    whose value was malformed, sorted.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    public: bool = False
    private: bool = False
    immutable: bool = False
    only_if_cached: bool = False
    invalid: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`: an action from :data:`ACTIONS` and why."""

    action: str
    reason: str


def _split_directives(value: str) -> list[str]:
    pieces = []
    for match in _PIECE_RE.finditer(value):
        piece = match.group(0).strip()
        if piece:
            pieces.append(piece)
    return pieces


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` gives no directives.

    Raises :class:`TypeError` when ``value`` is neither ``None`` nor a string.
    Malformed delta-seconds values never raise; see :attr:`CacheControl.invalid`.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(value).__name__}")
    numbers: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for piece in _split_directives(value):
        name, sep, raw = piece.partition("=")
        name = name.strip().lower()
        raw = raw.strip()
        if len(raw) >= 2 and raw[0] == raw[-1] == '"':
            raw = raw[1:-1]
        if name in _DELTA_NAMES:
            number = int(raw) if sep and _DIGITS_RE.fullmatch(raw) else None
            if number is None or (name in numbers and numbers[name] != number):
                invalid.add(name)
                numbers[name] = None
            elif name not in numbers:
                numbers[name] = number
        elif name in _FLAG_NAMES:
            flags.add(name)
        # Unknown directives are ignored (RFC 9111 section 5.2.3).
    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        stale_if_error=numbers.get("stale-if-error"),
        min_fresh=numbers.get("min-fresh"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        public="public" in flags,
        private="private" in flags,
        immutable="immutable" in flags,
        only_if_cached="only-if-cached" in flags,
        invalid=tuple(sorted(invalid)),
    )


def parse_age(value: str | None) -> int | None:
    """Return the ``Age`` header as seconds, or ``None`` when absent or malformed."""
    if value is None or not isinstance(value, str):
        return None
    stripped = value.strip()
    if not _DIGITS_RE.fullmatch(stripped):
        return None
    return int(stripped)


def _check_seconds(name: str, value: object, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")


def _check_control(name: str, value: object) -> None:
    if not isinstance(value, CacheControl):
        raise TypeError(f"{name} must be a CacheControl, got {type(value).__name__}")


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_lifetime: int | None = None,
) -> int | None:
    """Return the explicit freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` in preference to ``max-age``.  An invalid
    governing value (malformed ``max-age``, or malformed ``s-maxage`` in a
    shared cache) yields ``0``: the response is stale on arrival.  When neither
    directive applies, ``expires_lifetime`` (already computed by the caller from
    ``Expires`` minus ``Date``, may be negative) is returned, clamped at ``0``,
    or ``None`` when no lifetime information exists at all.
    """
    _check_control("response", response)
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    if expires_lifetime is not None and isinstance(expires_lifetime, bool):
        raise TypeError("expires_lifetime must be an integer or None")
    if expires_lifetime is not None and not isinstance(expires_lifetime, int):
        raise TypeError(f"expires_lifetime must be an integer or None, got {type(expires_lifetime).__name__}")
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires_lifetime is None:
        return None
    return max(0, expires_lifetime)


def current_age(
    *,
    now: int,
    date: int,
    response_time: int,
    request_time: int,
    age: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` value, ``age`` the parsed ``Age`` header
    (``None`` when absent), and ``response_time``/``request_time`` the local
    times the response was received and the request was sent.  Requires
    ``request_time <= response_time <= now``; otherwise :class:`ValueError`.
    """
    _check_seconds("now", now)
    _check_seconds("date", date)
    _check_seconds("response_time", response_time)
    _check_seconds("request_time", request_time)
    _check_seconds("age", age, allow_none=True)
    if not request_time <= response_time <= now:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    lifetime: int | None,
    age: int,
) -> CacheDecision:
    """Decide what a cache does with a stored response.

    ``lifetime`` is the result of :func:`freshness_lifetime` (``None`` when the
    response has no freshness information, which makes it stale) and ``age`` the
    result of :func:`current_age`.  Rules, first match wins:

    1. ``no-store`` on the request or response: ``bypass``.
    2. ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or response: ``revalidate``.
    4. Fresh (``age`` below ``lifetime``, and within the request ``max-age``
       and ``min-fresh`` limits): ``store_fresh``.
    5. Request ``only-if-cached`` with a stale response: ``bypass``.
    6. ``must-revalidate`` (or ``proxy-revalidate`` in a shared cache) with a
       stale response: ``revalidate``.
    7. Stale within ``stale-while-revalidate``: ``serve_stale``.
    8. Otherwise: ``revalidate``.
    """
    _check_control("response", response)
    if request is not None:
        _check_control("request", request)
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    _check_seconds("age", age)
    _check_seconds("lifetime", lifetime, allow_none=True)
    req = request if request is not None else CacheControl()

    if req.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in a shared cache")
    if req.no_cache or response.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")

    fresh = lifetime is not None and age < lifetime
    if fresh and req.max_age is not None and age > req.max_age:
        fresh = False
    if fresh and req.min_fresh is not None and age + req.min_fresh >= lifetime:
        fresh = False
    if fresh:
        return CacheDecision(STORE_FRESH, "fresh")

    if req.only_if_cached:
        return CacheDecision(BYPASS, "only-if-cached and stale")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    if must_revalidate:
        return CacheDecision(REVALIDATE, "stale and must-revalidate")
    if lifetime is not None and response.stale_while_revalidate is not None:
        staleness = age - lifetime
        if staleness <= response.stale_while_revalidate:
            return CacheDecision(SERVE_STALE, "stale within stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")
