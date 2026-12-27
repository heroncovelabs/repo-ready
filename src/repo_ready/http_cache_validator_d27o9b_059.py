"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

:func:`parse_cache_control` turns a ``Cache-Control`` header value (request or
response) into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted-string values are unquoted, and the first of any
duplicated directive wins unless the duplicates disagree, in which case the
directive is marked malformed.

A delta-seconds value (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
is *malformed* when it is missing, negative, or contains anything other than
the digits 0-9 (optionally wrapped in double quotes).  A malformed freshness
directive makes the response stale.  In a shared cache a malformed
``s-maxage`` does not fall back to ``max-age``; a private cache ignores
``s-maxage`` entirely.  Values above ``2**31`` are clamped to ``2**31``
(RFC 9111, section 1.2.2).

:func:`decide` combines the request and response directives with the entry's
timing (RFC 9111, section 4.2.3 current age) and returns one of four
deterministic actions:

* ``bypass`` - do not store or serve from cache; forward to the origin.
* ``store_fresh`` - store the response and serve it as fresh.
* ``serve_stale`` - serve the stale response while revalidating in the
  background (within ``stale-while-revalidate``).
* ``revalidate`` - the stored response must be revalidated with the origin
  before use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Final, Literal

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_age",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide",
]

MAX_DELTA_SECONDS: Final[int] = 2**31

Action = Literal["bypass", "store_fresh", "serve_stale", "revalidate"]

_DIGITS = re.compile(r"[0-9]+")
_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage``, ``stale_while_revalidate`` hold the clamped
    integer value, or ``None`` when absent or malformed.  The matching
    ``*_malformed`` flag is set when the directive is present but malformed.
    ``directives`` maps every lower-cased directive name to its raw value
    (``None`` for bare directives).
    """

    directives: dict[str, str | None] = field(default_factory=dict)
    max_age: int | None = None
    max_age_malformed: bool = False
    s_maxage: int | None = None
    s_maxage_malformed: bool = False
    stale_while_revalidate: int | None = None
    stale_while_revalidate_malformed: bool = False
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = frozenset()

    def has(self, name: str) -> bool:
        return name.lower() in self.directives


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`, with the numbers used to reach it."""

    action: Action
    reason: str
    freshness_lifetime: int
    current_age: int
    stale: bool


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value, returning ``None`` if malformed.

    Accepts digits only, optionally surrounded by double quotes and
    surrounding whitespace.  Values above ``2**31`` are clamped.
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
    """Split on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


def parse_cache_control(header: str | list[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    Never raises on malformed input; problems are reported through
    ``CacheControl.malformed`` and the ``*_malformed`` flags.
    """
    if header is None:
        return CacheControl()
    values = [header] if isinstance(header, str) else list(header)
    raw: dict[str, str | None] = {}
    malformed: set[str] = set()
    for value in values:
        for item in _split_directives(value):
            name, sep, arg = item.partition("=")
            name = name.strip().lower()
            if not _TOKEN.fullmatch(name):
                malformed.add(name or "<empty>")
                continue
            arg_value: str | None = _unquote(arg) if sep else None
            if name in raw:
                if raw[name] != arg_value:
                    malformed.add(name)
                continue
            raw[name] = arg_value

    def delta(name: str) -> tuple[int | None, bool]:
        if name not in raw:
            return None, False
        parsed = parse_delta_seconds(raw[name])
        if parsed is None:
            malformed.add(name)
            return None, True
        return parsed, False

    max_age, max_age_bad = delta("max-age")
    s_maxage, s_maxage_bad = delta("s-maxage")
    swr, swr_bad = delta("stale-while-revalidate")

    return CacheControl(
        directives=raw,
        max_age=max_age,
        max_age_malformed=max_age_bad,
        s_maxage=s_maxage,
        s_maxage_malformed=s_maxage_bad,
        stale_while_revalidate=swr,
        stale_while_revalidate_malformed=swr_bad,
        no_cache="no-cache" in raw,
        no_store="no-store" in raw,
        must_revalidate="must-revalidate" in raw,
        immutable="immutable" in raw,
        private="private" in raw,
        public="public" in raw,
        malformed=frozenset(malformed),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when missing or malformed."""
    return parse_delta_seconds(value)


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111, section 4.2.1).

    Returns 0 when no usable freshness directive applies, so the response is
    stale from the moment it is stored.
    """
    if shared and cc.s_maxage_malformed:
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age_malformed:
        return 0
    return cc.max_age or 0


def current_age(
    *,
    age_header: str | None,
    date_header: str | None,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111, section 4.2.3).

    Times are epoch seconds.  A missing or unparseable ``Date`` is taken to
    equal ``response_time``.  A malformed ``Age`` header is treated as
    maximally old, so the response fails safe to stale.
    """
    apparent_age = 0.0
    if date_header is not None:
        try:
            date_epoch = parsedate_to_datetime(date_header).timestamp()
        except (TypeError, ValueError, IndexError, OverflowError):
            date_epoch = response_time
        apparent_age = max(0.0, response_time - date_epoch)

    if age_header is None:
        age_value = 0
    else:
        parsed = parse_age(age_header)
        age_value = MAX_DELTA_SECONDS if parsed is None else parsed

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    *,
    request_cache_control: str | list[str] | None,
    response_cache_control: str | list[str] | None,
    shared: bool,
    age_header: str | None = None,
    date_header: str | None = None,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    Precedence: ``no-store`` (request or response) and private responses in a
    shared cache give ``bypass``; then ``no-cache`` (request or response)
    forces ``revalidate``; then the freshness lifetime and current age are
    compared, with ``stale-while-revalidate`` allowing ``serve_stale``.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        age_header=age_header,
        date_header=date_header,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def result(action: Action, reason: str, stale: bool) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age, stale)

    if req.no_store:
        return result("bypass", "request no-store", False)
    if resp.no_store:
        return result("bypass", "response no-store", False)
    if shared and resp.private:
        return result("bypass", "private response in shared cache", False)

    if req.no_cache:
        return result("revalidate", "request no-cache", age > lifetime)
    if resp.no_cache:
        return result("revalidate", "response no-cache", age > lifetime)

    if req.max_age is not None and age > req.max_age:
        return result("revalidate", "request max-age exceeded", age > lifetime)

    if age < lifetime:
        return result("store_fresh", "fresh", False)

    if resp.must_revalidate:
        return result("revalidate", "stale and must-revalidate", True)

    swr = 0 if resp.stale_while_revalidate_malformed else (resp.stale_while_revalidate or 0)
    if swr > 0 and age - lifetime <= swr:
        return result("serve_stale", "stale within stale-while-revalidate", True)
    return result("revalidate", "stale", True)
