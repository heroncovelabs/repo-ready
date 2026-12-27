"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

Pure standard library.  The module has three layers:

* :func:`parse_cache_control` turns a request or response ``Cache-Control``
  header into a :class:`CacheControl` value.  Directive names are matched
  case-insensitively.  Delta-seconds arguments must be made only of the digits
  ``0``-``9`` (optionally in quotes); anything else -- missing, negative,
  fractional, signed or otherwise non-numeric -- is *malformed* and recorded in
  :attr:`CacheControl.malformed` instead of raising.  Values above ``2**31``
  are clamped to ``2**31`` (RFC 9111, 1.2.2).
* :func:`freshness_lifetime` and :func:`current_age` compute the freshness
  lifetime and the current age of a stored response (RFC 9111, 4.2).
* :func:`evaluate_cache_action` combines both with the request directives and
  returns one of four deterministic actions:

  ``store_fresh``
      The response may be stored and served as fresh.
  ``revalidate``
      A stored response must be validated with the origin before use.
  ``serve_stale``
      The response is stale but within its ``stale-while-revalidate``
      window; it may be served while a revalidation runs in the background.
  ``bypass``
      The response must not be stored or served from the cache; the request
      goes to the origin.

Malformed freshness directives make the response stale: a malformed
``max-age`` yields a lifetime of 0, and in a shared cache a malformed
``s-maxage`` yields 0 as well and never falls back to ``max-age``.  A private
cache ignores ``s-maxage`` altogether.  A malformed ``Age`` header is treated as
the clamped maximum age, so the response is stale.
"""

from __future__ import annotations

import email.utils
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DIGITS = frozenset("0123456789")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when the directive is absent *or*
    malformed; use :meth:`has` to tell the two apart.  Malformed directive
    names are listed in :attr:`malformed`, unrecognised ones in
    :attr:`unknown`.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    malformed: tuple[str, ...] = field(default=())
    unknown: tuple[str, ...] = field(default=())

    def has(self, name: str) -> bool:
        """Return True when delta directive *name* is present, valid or not."""
        name = name.lower()
        if name == "max-age":
            return self.max_age is not None or name in self.malformed
        if name == "s-maxage":
            return self.s_maxage is not None or name in self.malformed
        if name == "stale-while-revalidate":
            return (
                self.stale_while_revalidate is not None or name in self.malformed
            )
        raise ValueError(f"not a delta-seconds directive: {name!r}")


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`evaluate_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(raw: str | None) -> int | None:
    """Parse a delta-seconds value, returning ``None`` when malformed.

    Accepts only ASCII digits, optionally surrounded by double quotes and
    optional whitespace.  Values above ``2**31`` are clamped to ``2**31``.
    """
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1].strip()
    if not value or not _DIGITS.issuperset(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _normalise_header(header: str | Iterable[str] | None) -> str:
    if header is None:
        return ""
    if isinstance(header, str):
        return header
    return ",".join(str(h) for h in header)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value (request or response).

    Never raises for malformed input; problems are reported through
    :attr:`CacheControl.malformed`.
    """
    values: dict[str, int | None] = {}
    flags: dict[str, bool] = {name: False for name in _FLAG_DIRECTIVES}
    malformed: list[str] = []
    unknown: list[str] = []

    for element in _split_directives(_normalise_header(header)):
        name, sep, arg = element.partition("=")
        name = name.strip().lower()
        arg = arg.strip() if sep else None

        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(arg)
            if parsed is None:
                malformed.append(name)
                values[name] = None
                continue
            if name in values and values[name] != parsed:
                # Conflicting repeated values are malformed (RFC 9111, 4.2.1).
                malformed.append(name)
                values[name] = None
            elif name not in values:
                values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            # Flags with a field-name argument (no-cache="Set-Cookie") still
            # apply; the argument scoping is not modelled here.
            flags[name] = True
        elif name:
            unknown.append(name)

    # A malformed delta directive is stored as None in ``values``, so a later
    # valid repeat cannot revive it.
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        must_revalidate=flags["must-revalidate"],
        proxy_revalidate=flags["proxy-revalidate"],
        immutable=flags["immutable"],
        malformed=tuple(dict.fromkeys(malformed)),
        unknown=tuple(dict.fromkeys(unknown)),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111, 4.2.1).

    A shared cache uses ``s-maxage`` when present, valid or malformed; a
    malformed value gives 0 and does not fall back to ``max-age``.  A private
    cache ignores ``s-maxage``.  Without a usable directive the lifetime is 0.
    """
    if shared and response.has("s-maxage"):
        return response.s_maxage or 0
    return response.max_age or 0


def _parse_http_date(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    return parsed.timestamp()


def current_age(
    *,
    date: str | None,
    age: str | None,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111, 4.2.3).

    *request_time*, *response_time* and *now* are epoch seconds.  A missing or
    invalid ``Date`` uses *response_time*.  A missing ``Age`` counts as 0; a
    malformed ``Age`` counts as :data:`MAX_DELTA_SECONDS`, so the response is
    stale.
    """
    date_value = _parse_http_date(date)
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)

    if age is None or (isinstance(age, str) and not age.strip()):
        age_value = 0
    else:
        parsed_age = parse_delta_seconds(age)
        age_value = MAX_DELTA_SECONDS if parsed_age is None else parsed_age

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def evaluate_cache_action(
    request_cache_control: str | Iterable[str] | None,
    response_cache_control: str | Iterable[str] | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: str | None = None,
    age: str | None = None,
    has_validator: bool = False,
) -> CacheDecision:
    """Decide what a cache does with a response for a request.

    *shared* selects a shared cache (``s-maxage`` applies; ``private``
    responses are not stored) or a private cache.  *has_validator* is True
    when the response carries an ``ETag`` or ``Last-Modified`` header, which
    is needed to revalidate.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response -> ``bypass``.
    2. ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or the response -> ``revalidate``
       (``bypass`` without a validator).
    4. Fresh (current age below the lifetime, which a request ``max-age``
       can only reduce) -> ``store_fresh``.
    5. Stale within ``stale-while-revalidate`` and not ``must-revalidate``
       (``proxy-revalidate`` and an ``s-maxage`` also count in a shared cache)
       -> ``serve_stale``.
    6. Otherwise -> ``revalidate`` with a validator, else ``bypass``.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)

    lifetime = freshness_lifetime(resp, shared=shared)
    age_now = current_age(
        date=date,
        age=age,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )
    base = dict(freshness_lifetime=lifetime, current_age=age_now)

    if req.no_store:
        return CacheDecision(ACTION_BYPASS, reason="request no-store", **base)
    if resp.no_store:
        return CacheDecision(ACTION_BYPASS, reason="response no-store", **base)
    if shared and resp.private:
        return CacheDecision(
            ACTION_BYPASS, reason="private response in shared cache", **base
        )

    if req.no_cache or resp.no_cache:
        source = "request" if req.no_cache else "response"
        if has_validator:
            return CacheDecision(
                ACTION_REVALIDATE, reason=f"{source} no-cache", **base
            )
        return CacheDecision(
            ACTION_BYPASS, reason=f"{source} no-cache without validator", **base
        )

    effective = lifetime
    if req.has("max-age"):
        request_max = req.max_age if req.max_age is not None else 0
        effective = min(effective, request_max)

    if age_now < effective:
        return CacheDecision(ACTION_STORE_FRESH, reason="fresh", **base)

    staleness = age_now - effective
    must_revalidate = resp.must_revalidate or (
        shared and (resp.proxy_revalidate or resp.has("s-maxage"))
    )
    swr = resp.stale_while_revalidate or 0
    if not must_revalidate and swr > 0 and staleness <= swr:
        return CacheDecision(
            ACTION_SERVE_STALE,
            reason="stale within stale-while-revalidate",
            **base,
        )

    if has_validator:
        return CacheDecision(ACTION_REVALIDATE, reason="stale", **base)
    return CacheDecision(ACTION_BYPASS, reason="stale without validator", **base)
