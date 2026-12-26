"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value into a :class:`CacheControl`; :func:`freshness_lifetime` and
:func:`current_age` implement RFC 9111 sections 4.2.1 and 4.2.3; and
:func:`decide` maps a stored response and the request onto one of the
deterministic actions in :data:`ACTIONS`:

``bypass``
    Neither store nor serve from the cache (``no-store`` on either side, or
    a ``private`` response in a shared cache).
``store_fresh``
    The response is fresh and may be served from the cache.
``serve_stale``
    The response is stale, but ``stale-while-revalidate`` allows serving it
    while a revalidation runs in the background.
``revalidate``
    The response must be revalidated with the origin before use.

Directive names and token values are case-insensitive.  Numeric values are
``delta-seconds``: only the digits ``0``-``9``, optionally inside a quoted
string.  Values above ``2**31`` count as ``2**31``.  A value that is missing,
negative or holds anything else is *malformed*; malformed directives are
recorded in :attr:`CacheControl.malformed` and never raise.  Freshness
directives fail closed: a malformed ``max-age`` makes the response stale, and
in a shared cache so does a malformed ``s-maxage``, which does not fall back
to ``max-age``.  A private cache ignores ``s-maxage`` altogether.  A malformed
``Age`` header is treated as the maximum age, so the response is stale.

Heuristic freshness is not computed: a response without ``s-maxage``,
``max-age`` or ``Expires`` has a lifetime of zero.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

MAX_DELTA_SECONDS = 2**31

ACTIONS = ("bypass", "store_fresh", "serve_stale", "revalidate")

_DELTA_RE = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``None`` means the directive is absent or malformed; use
    :meth:`is_malformed` to tell the two apart.  ``malformed`` holds the
    lower-case names of the directives whose value was unusable, including
    duplicates that disagree with each other.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name.lower() in self.malformed


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in whole seconds.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(value: str) -> list[str]:
    """Split a header value on commas that are outside quoted strings."""
    items: list[str] = []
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
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            if ch == '"':
                in_quotes = True
            buf.append(ch)
    items.append("".join(buf))
    return items


def _unquote(raw: str) -> str:
    """Return the content of a quoted-string, or ``raw`` when unquoted."""
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return raw


def _parse_delta(raw: str | None) -> int | None:
    """Parse ``delta-seconds``; return ``None`` when malformed."""
    if raw is None:
        return None
    text = _unquote(raw.strip())
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string gives an empty :class:`CacheControl`.  Any
    other non-string raises :class:`TypeError`; malformed content never does.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control value must be a str or None")

    numeric: dict[str, list[int | None]] = {name: [] for name in _NUMERIC_DIRECTIVES}
    flags: set[str] = set()

    for item in _split_directives(value):
        item = item.strip()
        if not item:
            continue
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        if name in numeric:
            if not sep:
                numeric[name].append(None)
            else:
                numeric[name].append(_parse_delta(raw))
        elif name in _FLAG_DIRECTIVES:
            # A field-name argument such as no-cache="Set-Cookie" is accepted
            # and treated as the bare directive, which is the safe reading.
            flags.add(name)
        # Unknown directives are ignored, as RFC 9111 section 5.2.3 requires.

    malformed: set[str] = set()
    resolved: dict[str, int | None] = {}
    for name, values in numeric.items():
        if not values:
            continue
        if any(v is None for v in values) or len(set(values)) > 1:
            malformed.add(name)
        else:
            resolved[name] = values[0]

    return CacheControl(
        max_age=resolved.get("max-age"),
        s_maxage=resolved.get("s-maxage"),
        stale_while_revalidate=resolved.get("stale-while-revalidate"),
        stale_if_error=resolved.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags or "proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def _header(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


def _parse_http_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _age_header(headers: Mapping[str, str] | None) -> int:
    """Return the ``Age`` value; a malformed value counts as the maximum."""
    raw = _header(headers, "Age")
    if raw is None:
        return 0
    value = _parse_delta(raw)
    return MAX_DELTA_SECONDS if value is None else value


def freshness_lifetime(
    response_headers: Mapping[str, str],
    *,
    shared: bool = True,
    response_time: float | None = None,
) -> int:
    """Return the freshness lifetime of a response in whole seconds.

    Precedence follows RFC 9111 section 4.2.1: ``s-maxage`` (shared caches
    only), then ``max-age``, then ``Expires`` minus ``Date``.  ``Date`` falls
    back to ``response_time`` when absent.  Malformed freshness values give 0.
    """
    cc = parse_cache_control(_header(response_headers, "Cache-Control"))

    if shared and cc.is_malformed("s-maxage"):
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage

    if cc.is_malformed("max-age"):
        return 0
    if cc.max_age is not None:
        return cc.max_age

    expires_raw = _header(response_headers, "Expires")
    if expires_raw is None:
        return 0
    expires = _parse_http_date(expires_raw)
    if expires is None:
        return 0
    date = _parse_http_date(_header(response_headers, "Date"))
    if date is None:
        date = response_time
    if date is None:
        return 0
    lifetime = int(expires - date)
    return max(0, min(lifetime, MAX_DELTA_SECONDS))


def current_age(
    response_headers: Mapping[str, str],
    *,
    now: float,
    request_time: float | None = None,
    response_time: float | None = None,
) -> int:
    """Return the current age of a response in whole seconds (RFC 9111 4.2.3).

    ``request_time`` and ``response_time`` default to ``now``.  ``Date`` falls
    back to ``response_time`` when absent or unparseable.
    """
    if response_time is None:
        response_time = now
    if request_time is None:
        request_time = response_time

    date = _parse_http_date(_header(response_headers, "Date"))
    if date is None:
        date = response_time

    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = _age_header(response_headers) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_headers: Mapping[str, str],
    request_headers: Mapping[str, str] | None = None,
    *,
    now: float,
    shared: bool = True,
    request_time: float | None = None,
    response_time: float | None = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response for a request.

    Checks run in this order: ``no-store`` on the request or response, then a
    ``private`` response in a shared cache (both ``bypass``); ``no-cache`` on
    either side and a request ``max-age`` the response is too old for
    (``revalidate``); fresh responses (``store_fresh``); then stale responses,
    which may be served only when ``must-revalidate`` is absent and the
    ``stale-while-revalidate`` window still covers the staleness
    (``serve_stale``), and otherwise ``revalidate``.
    """
    req = parse_cache_control(_header(request_headers, "Cache-Control"))
    resp = parse_cache_control(_header(response_headers, "Cache-Control"))

    lifetime = freshness_lifetime(response_headers, shared=shared, response_time=response_time)
    age = current_age(
        response_headers,
        now=now,
        request_time=request_time,
        response_time=response_time,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store or resp.no_store:
        return result("bypass", "no-store")
    if shared and resp.private:
        return result("bypass", "private response in shared cache")
    if req.no_cache or resp.no_cache:
        return result("revalidate", "no-cache")
    if req.max_age is not None and age > req.max_age:
        return result("revalidate", "request max-age exceeded")

    staleness = age - lifetime
    if staleness < 0:
        return result("store_fresh", "fresh")

    if resp.must_revalidate:
        return result("revalidate", "stale and must-revalidate")
    swr = resp.stale_while_revalidate
    if swr is not None and staleness <= swr:
        return result("serve_stale", "stale within stale-while-revalidate")
    return result("revalidate", "stale")
