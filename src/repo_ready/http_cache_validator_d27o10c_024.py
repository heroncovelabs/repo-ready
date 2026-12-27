"""RFC 9111 ``Cache-Control`` parsing and cache decision engine.

The module has three layers:

* :func:`parse_cache_control` turns a ``Cache-Control`` header (request or
  response) into a :class:`CacheControl` record.  Directive names are matched
  case-insensitively.  Delta-seconds values (``max-age``, ``s-maxage``,
  ``stale-while-revalidate``) must consist only of the digits ``0``-``9``,
  optionally wrapped in double quotes; anything else (missing value, negative,
  decimal, signed, embedded spaces, conflicting duplicates) is *malformed* and
  is recorded in :attr:`CacheControl.malformed` instead of raising.  Values
  above ``2**31`` are clamped to ``2**31`` (RFC 9111 section 1.2.2).
* :func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
  and 4.2.3.  For a shared cache ``s-maxage`` takes precedence over
  ``max-age``; a malformed ``s-maxage`` makes the response immediately stale
  and does *not* fall back to ``max-age``.  A private cache ignores
  ``s-maxage`` entirely.  A malformed ``max-age`` yields a lifetime of zero.
* :func:`decide_cache_action` maps request/response directives and the current
  age onto one of four :class:`CacheAction` values.

Only the standard library is used.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Upper bound for delta-seconds values (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DELTA_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "private",
    "public",
    "immutable",
)
_KNOWN = frozenset(_DELTA_DIRECTIVES + _FLAG_DIRECTIVES)


class CacheAction(str, enum.Enum):
    """Outcome of :func:`decide_cache_action`.

    * ``STORE_FRESH``: the response may be stored and used without revalidation.
    * ``REVALIDATE``: the stored response must be revalidated with the origin.
    * ``SERVE_STALE``: the stale response may be served while revalidation runs
      in the background (``stale-while-revalidate``).
    * ``BYPASS``: the response must not be stored or served from cache.
    """

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    the directive is absent *or* malformed; use :attr:`present` and
    :attr:`malformed` to tell those cases apart.  Flag directives are booleans;
    a qualified form such as ``no-cache="Set-Cookie"`` sets the flag, which is
    the conservative reading.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    present: frozenset = field(default_factory=frozenset)
    malformed: frozenset = field(default_factory=frozenset)
    unknown: frozenset = field(default_factory=frozenset)


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return a delta-seconds value, or ``None`` if it is malformed.

    The value must be digits ``0``-``9`` only, optionally surrounded by one pair
    of double quotes.  The result is clamped to :data:`MAX_DELTA_SECONDS`.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list:
    """Split on commas that are outside double-quoted strings."""
    parts = []
    buf = []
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
    return [p.strip() for p in parts if p.strip()]


def parse_cache_control(header: Union[None, str, Iterable[str]]) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values.

    Never raises for malformed input.  ``header`` may be ``None`` (no header),
    a single string, or an iterable of field lines which are joined with commas.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(str(h) for h in header)

    seen_values: dict = {}
    present = set()
    malformed = set()
    unknown = set()
    flags = {name: False for name in _FLAG_DIRECTIVES}

    for item in _split_directives(header):
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        present.add(name)
        if name in _DELTA_DIRECTIVES:
            if not sep:
                malformed.add(name)
                continue
            value = parse_delta_seconds(raw_value)
            if value is None:
                malformed.add(name)
                continue
            if name in seen_values and seen_values[name] != value:
                # Conflicting duplicates are not trustworthy.
                malformed.add(name)
                continue
            seen_values[name] = value
        elif name in _FLAG_DIRECTIVES:
            flags[name] = True
        else:
            unknown.add(name)

    # A directive that is malformed anywhere is malformed overall.
    for name in malformed:
        seen_values.pop(name, None)

    return CacheControl(
        max_age=seen_values.get("max-age"),
        s_maxage=seen_values.get("s-maxage"),
        stale_while_revalidate=seen_values.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        present=frozenset(present & _KNOWN),
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def _as_control(value: Union[None, str, Iterable[str], CacheControl]) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value; malformed values give ``None``."""
    return parse_delta_seconds(value)


def freshness_lifetime(cache_control: Union[None, str, CacheControl], *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response (RFC 9111 4.2.1).

    Shared cache: a present ``s-maxage`` wins; if it is malformed the lifetime
    is 0 and ``max-age`` is not consulted.  Private cache: ``s-maxage`` is
    ignored.  A malformed ``max-age`` gives 0.  Without an explicit directive
    the lifetime is 0 (heuristic freshness is not modelled).
    """
    cc = _as_control(cache_control)
    if shared and "s-maxage" in cc.present:
        return cc.s_maxage if cc.s_maxage is not None else 0
    if "max-age" in cc.present:
        return cc.max_age if cc.max_age is not None else 0
    return 0


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> int:
    """Return the current age of a response in whole seconds (RFC 9111 4.2.3).

    All times are epoch seconds.  ``date`` is the parsed ``Date`` header; when
    it is absent the response time is used.  A malformed ``Age`` header is
    rejected and contributes nothing.  Results are never negative.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    age_value = parse_age_header(age_header)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response_cache_control: Union[None, str, Iterable[str], CacheControl],
    request_cache_control: Union[None, str, Iterable[str], CacheControl] = None,
    *,
    shared: bool,
    age: int,
) -> CacheAction:
    """Decide what a cache should do with a response of the given age.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response, or a ``private`` response
       in a shared cache: ``BYPASS``.
    2. ``no-cache`` on the request or the response: ``REVALIDATE``.
    3. Response is fresh (age below the lifetime, where the request
       ``max-age`` may lower the lifetime; a malformed request ``max-age``
       counts as 0): ``STORE_FRESH``.
    4. Stale, ``must-revalidate`` set: ``REVALIDATE``.
    5. Stale, and the overage (age minus lifetime) is within
       ``stale-while-revalidate``: ``SERVE_STALE``.
    6. Otherwise: ``REVALIDATE``.

    ``immutable`` is parsed but does not change the decision, since it does not
    extend freshness.
    """
    resp = _as_control(response_cache_control)
    req = _as_control(request_cache_control)

    if req.no_store or resp.no_store:
        return CacheAction.BYPASS
    if shared and resp.private:
        return CacheAction.BYPASS
    if req.no_cache or resp.no_cache:
        return CacheAction.REVALIDATE

    lifetime = freshness_lifetime(resp, shared=shared)
    if "max-age" in req.present:
        request_limit = req.max_age if req.max_age is not None else 0
        lifetime = min(lifetime, request_limit)

    if age < lifetime:
        return CacheAction.STORE_FRESH
    if resp.must_revalidate:
        return CacheAction.REVALIDATE
    overage = age - lifetime
    if resp.stale_while_revalidate is not None and overage <= resp.stale_while_revalidate:
        return CacheAction.SERVE_STALE
    return CacheAction.REVALIDATE
