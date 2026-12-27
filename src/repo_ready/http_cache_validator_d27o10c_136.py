"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  The module offers four entry points:

:func:`parse_cache_control`
    Parse a ``Cache-Control`` field value (request or response) into a
    :class:`CacheControl`.  Directive names are case-insensitive.  Age-valued
    directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) that are
    missing, negative or not made only of the digits 0-9 (quotes allowed) are
    recorded in :attr:`CacheControl.malformed` and yield no value.

:func:`parse_delta_seconds`
    Parse a delta-seconds value.  Values above ``2**31`` count as ``2**31``.
    Returns ``None`` for malformed input instead of raising.

:func:`freshness_lifetime`
    Freshness lifetime of a response for a shared or a private cache.

:func:`current_age`
    Current age of a stored response (RFC 9111 section 4.2.3).

:func:`decide_cache_action`
    One of ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

Malformed-value rules (RFC 9111 section 1.2.2 and section 4.2.1):

* A malformed ``max-age`` makes the response stale (lifetime 0).
* In a shared cache a malformed ``s-maxage`` makes the response stale and
  does not fall back to ``max-age``.  A private cache ignores ``s-maxage``
  whether or not it is malformed.
* A malformed ``stale-while-revalidate`` grants no stale window.
* A malformed ``Age`` header is treated as the maximum age, ``2**31``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide_cache_action",
    "STORE_FRESH",
    "REVALIDATE",
    "SERVE_STALE",
    "BYPASS",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DIGITS = frozenset("0123456789")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "no-transform",
    "only-if-cached",
    "must-revalidate",
    "proxy-revalidate",
    "public",
    "private",
    "immutable",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Age fields hold the valid delta-seconds value, or ``None`` when the
    directive is absent or malformed.  Names of malformed age directives are
    listed in :attr:`malformed`.  Flag fields are ``True`` when present.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    public: bool = False
    private: bool = False
    immutable: bool = False
    malformed: frozenset = field(default_factory=frozenset)
    unknown: tuple = ()


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are outside quoted strings."""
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
        if ch == ",":
            parts.append("".join(buf))
            buf = []
            continue
        if ch == '"':
            in_quotes = True
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _unquote(text: str) -> str:
    """Remove surrounding quotes and backslash escapes from a value."""
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            else:
                out.append(ch)
        return "".join(out)
    return text


def parse_delta_seconds(value: Union[str, int, None]) -> Optional[int]:
    """Return the delta-seconds value, capped at ``2**31``, or ``None``.

    ``None``, negative numbers, signs, decimals, empty strings and anything
    other than ASCII digits (optionally wrapped in double quotes) are malformed
    and return ``None``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value < 0:
            return None
        return min(value, MAX_DELTA_SECONDS)
    if not isinstance(value, str):
        return None
    text = value.strip(" \t")
    text = _unquote(text)
    if not text or not set(text) <= _DIGITS:
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` field value.

    ``None`` or an empty string yields an empty :class:`CacheControl`.  Names
    are matched case-insensitively.  Repeated age directives must all carry
    the same valid value; otherwise the directive is malformed.  Unknown
    directives are kept in :attr:`CacheControl.unknown`.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control value must be a string or None")

    age_values: dict[str, list[Optional[str]]] = {name: [] for name in _AGE_DIRECTIVES}
    flags: set[str] = set()
    unknown: list[str] = []

    for raw in _split_directives(value):
        item = raw.strip(" \t")
        if not item:
            continue
        if "=" in item:
            name, _, arg = item.partition("=")
            name = name.strip(" \t").lower()
            arg = arg.strip(" \t")
            has_arg = True
        else:
            name = item.lower()
            arg = ""
            has_arg = False

        if name in _AGE_DIRECTIVES:
            age_values[name].append(arg if has_arg else None)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        else:
            unknown.append(name)

    parsed: dict[str, Optional[int]] = {}
    malformed: set[str] = set()
    for name in _AGE_DIRECTIVES:
        occurrences = age_values[name]
        if not occurrences:
            parsed[name] = None
            continue
        numbers = [parse_delta_seconds(v) if v is not None else None for v in occurrences]
        if any(n is None for n in numbers) or len(set(numbers)) != 1:
            malformed.add(name)
            parsed[name] = None
        else:
            parsed[name] = numbers[0]

    return CacheControl(
        max_age=parsed["max-age"],
        s_maxage=parsed["s-maxage"],
        stale_while_revalidate=parsed["stale-while-revalidate"],
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        public="public" in flags,
        private="private" in flags,
        immutable="immutable" in flags,
        malformed=frozenset(malformed),
        unknown=tuple(unknown),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for the given cache type.

    Shared cache: a valid ``s-maxage`` wins over ``max-age``.  A malformed
    ``s-maxage`` yields 0 and does not fall back to ``max-age``.  Private
    cache: ``s-maxage`` is ignored.  A malformed ``max-age`` yields 0.
    Without a usable directive the lifetime is 0.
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
    date_value: Optional[float] = None,
    age_header: Union[str, int, None] = None,
) -> float:
    """Return the current age of a stored response in seconds.

    Follows RFC 9111 section 4.2.3 with times given as epoch seconds.  A
    missing ``date_value`` is taken as ``response_time``.  The ``Age`` header
    is parsed with :func:`parse_delta_seconds`; a missing header counts as 0
    and a malformed one counts as ``2**31``.
    """
    if date_value is None:
        date_value = response_time
    if age_header is None:
        age_value = 0
    else:
        parsed = parse_delta_seconds(age_header)
        age_value = MAX_DELTA_SECONDS if parsed is None else parsed

    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def decide_cache_action(
    response_cache_control: Union[str, None, CacheControl],
    *,
    request_cache_control: Union[str, None, CacheControl] = None,
    shared: bool = True,
    age: float = 0,
) -> CacheDecision:
    """Decide what a cache does with a response of the given current age.

    * ``bypass``: the response or the request forbids storage (``no-store``),
      or a shared cache receives a ``private`` response.
    * ``revalidate``: the response must be checked with the origin before use
      (``no-cache``, a request ``no-cache``, stale without a usable
      stale-while-revalidate window, or stale with ``must-revalidate``).
    * ``store_fresh``: fresh (``age`` below the lifetime), store and serve.
    * ``serve_stale``: stale, but within ``stale-while-revalidate`` of the
      lifetime, and not ``must-revalidate``; serve and revalidate in the
      background.

    A request ``max-age`` caps the lifetime, and a malformed request
    ``max-age`` caps it at 0.  Storage rules take precedence over freshness.
    """
    res = (
        response_cache_control
        if isinstance(response_cache_control, CacheControl)
        else parse_cache_control(response_cache_control)
    )
    req = (
        request_cache_control
        if isinstance(request_cache_control, CacheControl)
        else parse_cache_control(request_cache_control)
    )
    current = float(age)

    if req.no_store or res.no_store:
        return CacheDecision(BYPASS, 0, current, "no-store")
    if shared and res.private:
        return CacheDecision(BYPASS, 0, current, "private response in shared cache")

    lifetime = freshness_lifetime(res, shared=shared)
    if "max-age" in req.malformed:
        lifetime = 0
    elif req.max_age is not None:
        lifetime = min(lifetime, req.max_age)

    if res.no_cache:
        return CacheDecision(REVALIDATE, lifetime, current, "no-cache")
    if req.no_cache:
        return CacheDecision(REVALIDATE, lifetime, current, "request no-cache")

    if current < lifetime:
        return CacheDecision(STORE_FRESH, lifetime, current, "fresh")

    if res.must_revalidate:
        return CacheDecision(REVALIDATE, lifetime, current, "stale, must-revalidate")

    swr = res.stale_while_revalidate or 0
    if current < lifetime + swr:
        return CacheDecision(SERVE_STALE, lifetime, current, "stale-while-revalidate")

    return CacheDecision(REVALIDATE, lifetime, current, "stale")
