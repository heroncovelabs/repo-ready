"""RFC 9111 Cache-Control parsing and freshness / revalidation decisions.

Pure standard library.  The module offers four building blocks:

:func:`parse_cache_control`
    Parse a request or response ``Cache-Control`` header (a string, a list of
    header values, or ``None``) into a :class:`CacheControl`.  Directive names
    are case-insensitive.  Delta-seconds directives (``max-age``, ``s-maxage``,
    ``stale-while-revalidate``) are validated: a value that is missing,
    negative, or holds anything other than the digits ``0`` to ``9`` (optionally
    in double quotes) is *malformed* and its name is recorded in
    :attr:`CacheControl.malformed`.  Values above ``2**31`` count as ``2**31``.
:func:`freshness_lifetime`
    Freshness lifetime of a stored response for a shared or a private cache.
:func:`current_age`
    Current age of a stored response (RFC 9111, section 4.2.3).
:func:`decide`
    The cache action for a request against a stored response: ``store_fresh``,
    ``revalidate``, ``serve_stale`` or ``bypass``.

A malformed ``max-age`` makes the response stale at once (lifetime 0).  In a
shared cache a malformed ``s-maxage`` also makes it stale and does not fall
back to ``max-age``.  A private cache ignores ``s-maxage`` altogether.
"""

from __future__ import annotations

import dataclasses
import email.utils
import re
from collections.abc import Iterable

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "ACTIONS",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide",
]

#: Delta-seconds values above this are clamped to it (RFC 9111, section 1.2.2).
MAX_DELTA_SECONDS = 2**31

#: The four cache actions :func:`decide` can return.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_DIGITS = re.compile(r"[0-9]+")
_KNOWN_FLAGS = ("no-cache", "no-store", "private", "public", "immutable", "must-revalidate")


@dataclasses.dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent *or* malformed; :attr:`malformed` tells the two cases apart.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    malformed: frozenset[str] = frozenset()
    present: frozenset[str] = frozenset()
    extensions: tuple[tuple[str, str | None], ...] = ()


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`: an action and the rule that produced it."""

    action: str
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value of ``value``, or ``None`` if malformed.

    Surrounding whitespace and one pair of double quotes are allowed.  Only
    ASCII digits count, so ``-1``, ``1.5``, ``+1``, ``0x10`` and ``""`` are
    rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            buf.append(ch)
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _normalise_header(value: str | Iterable[str] | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ",".join(value)


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value into a :class:`CacheControl`.

    Never raises on bad input: unknown directives go to ``extensions`` and
    malformed delta-seconds values go to ``malformed``.
    """
    raw: dict[str, list[str | None]] = {}
    for item in _split_directives(_normalise_header(value)):
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        arg_value = arg.strip() if sep else None
        raw.setdefault(name, []).append(arg_value)

    malformed: set[str] = set()
    delta: dict[str, int | None] = {}
    for name in _DELTA_DIRECTIVES:
        if name not in raw:
            continue
        parsed = [parse_delta_seconds(arg) for arg in raw[name]]
        if any(p is None for p in parsed) or len(set(parsed)) > 1:
            malformed.add(name)
            delta[name] = None
        else:
            delta[name] = parsed[0]

    extensions = tuple(
        (name, args[0])
        for name, args in raw.items()
        if name not in _DELTA_DIRECTIVES and name not in _KNOWN_FLAGS
    )
    return CacheControl(
        max_age=delta.get("max-age"),
        s_maxage=delta.get("s-maxage"),
        stale_while_revalidate=delta.get("stale-while-revalidate"),
        no_cache="no-cache" in raw,
        no_store="no-store" in raw,
        private="private" in raw,
        public="public" in raw,
        immutable="immutable" in raw,
        must_revalidate="must-revalidate" in raw,
        malformed=frozenset(malformed),
        present=frozenset(raw),
        extensions=extensions,
    )



def _as_control(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def _parse_http_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    date: str | None = None,
    expires: str | None = None,
) -> int:
    """Return the freshness lifetime of a response in seconds.

    * A shared cache uses a valid ``s-maxage`` first.  A malformed
      ``s-maxage`` gives lifetime 0 and does not fall back to ``max-age``.
    * A private cache ignores ``s-maxage`` entirely.
    * Otherwise a valid ``max-age`` is used; a malformed one gives 0.
    * Without either directive, ``Expires`` minus ``Date`` is used, clamped at
      0.  An unparseable ``Expires`` gives 0.  A missing or unparseable
      ``Date`` makes ``Expires`` unusable, so the lifetime is 0.
    * Otherwise the lifetime is 0 (heuristic freshness is not modelled).
    """
    resp = _as_control(response)
    if shared and "s-maxage" in resp.present:
        if "s-maxage" in resp.malformed:
            return 0
        return resp.s_maxage or 0
    if "max-age" in resp.present:
        if "max-age" in resp.malformed or resp.max_age is None:
            return 0
        return resp.max_age
    if expires is None:
        return 0
    expires_at = _parse_http_date(expires)
    date_at = _parse_http_date(date)
    if expires_at is None or date_at is None:
        return 0
    return max(0, min(int(expires_at - date_at), MAX_DELTA_SECONDS))


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: str | None = None,
    age: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111, section 4.2.3).

    ``date`` is the response's ``Date`` header.  ``age`` is its ``Age`` header;
    a malformed ``Age`` value counts as 0.  ``request_time`` defaults to
    ``response_time``, which makes the response delay 0.
    """
    date_at = _parse_http_date(date)
    apparent_age = max(0.0, response_time - date_at) if date_at is not None else 0.0
    age_value = parse_delta_seconds(age) or 0
    if request_time is None:
        request_time = response_time
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl | str | Iterable[str] | None,
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    freshness_lifetime: float,
    current_age: float,
) -> CacheDecision:
    """Choose the cache action for a request against a stored response.

    Rules, in order (the first match wins):

    1. ``no-store`` on the request or the response: ``bypass``.  This wins over
       freshness.
    2. A ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. A request ``max-age`` (malformed counts as 0) below the current age:
       ``revalidate``.
    5. Fresh (lifetime greater than age): ``store_fresh``.
    6. Stale, but within the response's ``stale-while-revalidate`` window:
       ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    req = _as_control(request)
    resp = _as_control(response)
    if req.no_store:
        return CacheDecision("bypass", "request no-store")
    if resp.no_store:
        return CacheDecision("bypass", "response no-store")
    if shared and resp.private:
        return CacheDecision("bypass", "private response in shared cache")
    if req.no_cache:
        return CacheDecision("revalidate", "request no-cache")
    if resp.no_cache:
        return CacheDecision("revalidate", "response no-cache")
    if "max-age" in req.malformed:
        return CacheDecision("revalidate", "malformed request max-age")
    if req.max_age is not None and current_age > req.max_age:
        return CacheDecision("revalidate", "request max-age exceeded")
    if freshness_lifetime > current_age:
        return CacheDecision("store_fresh", "fresh")
    window = resp.stale_while_revalidate or 0
    if window > 0 and current_age - freshness_lifetime <= window:
        return CacheDecision("serve_stale", "within stale-while-revalidate")
    return CacheDecision("revalidate", "stale")
