"""RFC 9111 ``Cache-Control`` parsing and cache decision helpers.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into an immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Age directives (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) must be non-negative integers; a malformed value
is ignored and its name is recorded in :attr:`CacheControl.invalid` instead of
raising.

``freshness_lifetime`` and ``compute_current_age`` implement the basic
freshness arithmetic, and ``decide_cache_action`` maps the result to one of the
deterministic actions :data:`STORE_FRESH`, :data:`REVALIDATE`,
:data:`SERVE_STALE` or :data:`BYPASS`.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "compute_current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "immutable", "private", "public"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` lists the names of age directives whose value was malformed
    (negative, non-integer, or missing), in the order they appeared.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple = ()


def _parse_delta_seconds(value: str) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed."""
    value = value.strip()
    if not value or not all("0" <= ch <= "9" for ch in value):
        return None
    return int(value)


def _split_directives(header: str) -> list:
    """Split on commas that are not inside a quoted-string."""
    parts = []
    current = []
    in_quote = False
    escaped = False
    for ch in header:
        if escaped:
            current.append(ch)
            escaped = False
        elif in_quote and ch == "\\":
            current.append(ch)
            escaped = True
        elif ch == '"':
            current.append(ch)
            in_quote = not in_quote
        elif ch == "," and not in_quote:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string yields a default :class:`CacheControl`.
    A non-string argument raises :class:`TypeError`.  Malformed age directives
    never raise; they are recorded in ``invalid``.  When an age directive
    appears more than once, the first valid value wins.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    fields: dict = {}
    flags: set = set()
    invalid: list = []
    for part in _split_directives(header):
        name, has_value, value = part.partition("=")[0], "=" in part, part.partition("=")[2]
        name = name.strip().lower()
        if not name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(value) if has_value else None
            if seconds is None:
                invalid.append(name)
            elif fields.get(name) is None:
                fields[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    return CacheControl(
        max_age=fields.get("max-age"),
        s_maxage=fields.get("s-maxage"),
        stale_while_revalidate=fields.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache uses ``s-maxage`` when present, overriding ``max-age``.
    A private cache ignores ``s-maxage``.  Without either, the lifetime is 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    age_header: Optional[str], *, stored_at: float, now: float
) -> int:
    """Return the current age in whole seconds.

    The ``Age`` header value is the initial age; a malformed or negative value
    counts as 0.  The resident time is ``now - stored_at``, clamped at 0 to
    tolerate clock skew.
    """
    initial = 0
    if age_header is not None:
        parsed = _parse_delta_seconds(age_header)
        if parsed is not None:
            initial = parsed
    resident = max(0.0, now - stored_at)
    return int(initial + resident)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    current_age: int,
    shared: bool,
) -> str:
    """Return the cache action for a request/response pair.

    Precedence, highest first:

    1. ``no-store`` on either side, or ``private`` for a shared cache: ``bypass``.
    2. ``no-cache`` on either side: ``revalidate``.
    3. Age below the lifetime (request ``max-age`` may lower it): ``store_fresh``.
    4. Stale within ``stale-while-revalidate`` (not with ``must-revalidate``):
       ``serve_stale``.
    5. Otherwise: ``revalidate``.

    A negative ``current_age`` raises :class:`ValueError`.
    """
    if current_age < 0:
        raise ValueError("current_age must be non-negative")

    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if request.max_age is not None:
        lifetime = min(lifetime, request.max_age)
    if current_age < lifetime:
        return STORE_FRESH

    swr = response.stale_while_revalidate
    if not response.must_revalidate and swr is not None:
        if current_age - lifetime <= swr:
            return SERVE_STALE
    return REVALIDATE
