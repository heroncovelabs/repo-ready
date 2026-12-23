"""Parse resolv.conf text into nameservers, search domains and typed options.

:func:`parse_resolv_conf` returns a frozen :class:`ResolvConf` whose fields are
deterministic for a given input:

* ``nameservers`` - addresses from ``nameserver`` lines, in file order, each
  normalized with :mod:`ipaddress` (IPv4 or IPv6).
* ``search`` - domain names from the most recent ``search`` or ``domain``
  line.  As in glibc, a ``search`` line replaces the whole list and a
  ``domain`` line sets it to that single domain, whichever comes last.
  Names are lower-cased and a trailing dot is removed.
* ``options`` - a :class:`ResolvOptions` built from ``options`` lines.  Known
  integer options (``ndots``, ``timeout``, ``attempts``) are range-checked and
  known flags become booleans; repeated settings keep the last value.
  Unrecognised option words are kept verbatim, in order, in ``unknown``.
* ``unknown_directives`` - keywords this parser does not interpret, in order.

``#`` and ``;`` start a comment that runs to the end of the line.  Malformed
input raises :class:`ValueError` naming the offending line number.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, replace

DEFAULT_NDOTS = 1
DEFAULT_TIMEOUT = 5
DEFAULT_ATTEMPTS = 2
MAX_NDOTS = 15
MIN_TIMEOUT, MAX_TIMEOUT = 1, 30
MIN_ATTEMPTS, MAX_ATTEMPTS = 1, 5
MAX_DOMAIN_LENGTH = 253
MAX_LABEL_LENGTH = 63

_COMMENT_RE = re.compile(r"[#;]")
_DIGITS_RE = re.compile(r"[0-9]+")
_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")

# option word -> (ResolvOptions field, minimum, maximum)
_INT_OPTIONS: dict[str, tuple[str, int, int]] = {
    "ndots": ("ndots", 0, MAX_NDOTS),
    "timeout": ("timeout", MIN_TIMEOUT, MAX_TIMEOUT),
    "attempts": ("attempts", MIN_ATTEMPTS, MAX_ATTEMPTS),
}

# option word -> ResolvOptions boolean field
_FLAG_OPTIONS: dict[str, str] = {
    "edns0": "edns0",
    "inet6": "inet6",
    "no-aaaa": "no_aaaa",
    "no-check-names": "no_check_names",
    "no-reload": "no_reload",
    "no-tld-query": "no_tld_query",
    "rotate": "rotate",
    "single-request": "single_request",
    "single-request-reopen": "single_request_reopen",
    "trust-ad": "trust_ad",
    "use-vc": "use_vc",
}


@dataclass(frozen=True)
class ResolvOptions:
    """Typed values of the ``options`` directive, with glibc defaults."""

    ndots: int = DEFAULT_NDOTS
    timeout: int = DEFAULT_TIMEOUT
    attempts: int = DEFAULT_ATTEMPTS
    edns0: bool = False
    inet6: bool = False
    no_aaaa: bool = False
    no_check_names: bool = False
    no_reload: bool = False
    no_tld_query: bool = False
    rotate: bool = False
    single_request: bool = False
    single_request_reopen: bool = False
    trust_ad: bool = False
    use_vc: bool = False
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvConf:
    """The parsed content of one resolv.conf file."""

    nameservers: tuple[str, ...]
    search: tuple[str, ...]
    options: ResolvOptions
    unknown_directives: tuple[str, ...]


def _error(lineno: int, message: str) -> ValueError:
    return ValueError(f"resolv.conf line {lineno}: {message}")


def _strip_comment(raw_line: str) -> str:
    """Return the line content before any ``#`` or ``;`` comment marker."""
    return _COMMENT_RE.split(raw_line, maxsplit=1)[0]


def _parse_address(token: str, lineno: int) -> str:
    """Validate a nameserver address and return its normalized text form."""
    try:
        return str(ipaddress.ip_address(token))
    except ValueError:
        raise _error(lineno, f"invalid nameserver address {token!r}") from None


def _normalize_domain(token: str, lineno: int) -> str:
    """Validate a domain name and return it lower-cased without a trailing dot."""
    name = token[:-1] if token.endswith(".") else token
    if not name or len(name) > MAX_DOMAIN_LENGTH:
        raise _error(lineno, f"invalid domain name {token!r}")
    labels = name.lower().split(".")
    for label in labels:
        if len(label) > MAX_LABEL_LENGTH or not _LABEL_RE.fullmatch(label):
            raise _error(lineno, f"invalid domain name {token!r}")
    return ".".join(labels)


def _apply_option(options: ResolvOptions, word: str, lineno: int) -> ResolvOptions:
    """Return ``options`` updated with one word from an ``options`` line."""
    name, separator, value = word.partition(":")
    if name in _INT_OPTIONS:
        field_name, low, high = _INT_OPTIONS[name]
        if not separator:
            raise _error(lineno, f"option {name!r} requires a value")
        if _DIGITS_RE.fullmatch(value) is None:
            raise _error(lineno, f"option {name!r} value {value!r} is not an integer")
        number = int(value)
        if not low <= number <= high:
            raise _error(
                lineno,
                f"option {name!r} value {number} is outside {low}..{high}",
            )
        return replace(options, **{field_name: number})
    if name in _FLAG_OPTIONS:
        if separator:
            raise _error(lineno, f"option {name!r} takes no value")
        return replace(options, **{_FLAG_OPTIONS[name]: True})
    return replace(options, unknown=(*options.unknown, word))


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf content into a :class:`ResolvConf`.

    Blank and comment-only lines are skipped, and surrounding whitespace is
    ignored.  Empty input yields no nameservers, no search domains, default
    options and no unknown directives.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if a ``nameserver``, ``search``, ``domain`` or ``options``
            line is malformed, or an address, domain name or option value is
            invalid.  The message names the line number.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    nameservers: list[str] = []
    search: tuple[str, ...] = ()
    options = ResolvOptions()
    unknown_directives: list[str] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        content = _strip_comment(raw_line).strip()
        if not content:
            continue
        keyword, *args = content.split()

        if keyword == "nameserver":
            if len(args) != 1:
                raise _error(lineno, "nameserver takes exactly one address")
            nameservers.append(_parse_address(args[0], lineno))
        elif keyword == "search":
            if not args:
                raise _error(lineno, "search requires at least one domain")
            search = tuple(_normalize_domain(arg, lineno) for arg in args)
        elif keyword == "domain":
            if len(args) != 1:
                raise _error(lineno, "domain takes exactly one domain name")
            search = (_normalize_domain(args[0], lineno),)
        elif keyword == "options":
            if not args:
                raise _error(lineno, "options requires at least one option")
            for word in args:
                options = _apply_option(options, word, lineno)
        else:
            unknown_directives.append(keyword)

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=search,
        options=options,
        unknown_directives=tuple(unknown_directives),
    )
