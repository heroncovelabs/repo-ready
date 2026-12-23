"""Parse resolv.conf text into a typed, deterministic :class:`ResolvConf`.

Recognised directives:

* ``nameserver <ip>`` - appended in file order; each address must be a valid
  IPv4 or IPv6 address (a zone suffix such as ``%eth0`` is allowed).  The
  stored form is the canonical :func:`str` of the parsed address.
* ``domain <name>`` - exactly one name; the last ``domain`` line wins.
* ``search <name> ...`` - the whole search list; the last ``search`` line
  wins and an empty ``search`` line clears it.  A single trailing dot is
  stripped from each name.
* ``options <token> ...`` - tokens accumulate across lines.  ``attempts``,
  ``ndots`` and ``timeout`` take an integer value within a fixed range and
  the last occurrence wins.  The known boolean flags (``rotate``,
  ``use-vc``, ...) must not carry a value.  Unrecognised tokens are kept
  verbatim in ``unknown_options``.

Comments start with ``#`` or ``;`` and run to the end of the line.  Blank
lines and unrecognised directives (for example ``sortlist`` or ``lookup``)
are ignored.

Malformed input raises :class:`ValueError` naming the offending line number
and the directive; the message never echoes the value itself.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

NDOTS_RANGE = (0, 15)
TIMEOUT_RANGE = (1, 30)
ATTEMPTS_RANGE = (1, 5)
INTEGER_OPTIONS: dict[str, tuple[int, int]] = {
    "attempts": ATTEMPTS_RANGE,
    "ndots": NDOTS_RANGE,
    "timeout": TIMEOUT_RANGE,
}
FLAG_OPTIONS = frozenset(
    {
        "debug",
        "edns0",
        "inet6",
        "ip6-bytestring",
        "ip6-dotint",
        "no-aaaa",
        "no-check-names",
        "no-reload",
        "no-tld-query",
        "rotate",
        "single-request",
        "single-request-reopen",
        "trust-ad",
        "use-vc",
    }
)

_MAX_DOMAIN_LENGTH = 253
_LABEL_RE = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?")
_DIGITS_RE = re.compile(r"[0-9]+")
_COMMENT_RE = re.compile(r"[#;].*$")


@dataclass(frozen=True)
class ResolvConf:
    """The settings extracted from one resolv.conf file.

    ``None`` for ``domain``, ``attempts``, ``ndots`` and ``timeout`` means the
    option was not present.  ``flags`` and ``unknown_options`` are sorted and
    de-duplicated.
    """

    nameservers: tuple[str, ...] = ()
    domain: str | None = None
    search: tuple[str, ...] = ()
    attempts: int | None = None
    ndots: int | None = None
    timeout: int | None = None
    flags: tuple[str, ...] = ()
    unknown_options: tuple[str, ...] = ()


def _strip_comment(raw_line: str) -> str:
    """Remove a ``#`` or ``;`` comment and surrounding whitespace."""
    return _COMMENT_RE.sub("", raw_line).strip()


def _parse_nameserver(args: list[str], lineno: int) -> str:
    if len(args) != 1:
        raise ValueError(f"nameserver on line {lineno} needs exactly one address")
    try:
        return str(ipaddress.ip_address(args[0]))
    except ValueError:
        raise ValueError(f"invalid nameserver address on line {lineno}") from None


def _parse_domain_name(name: str, lineno: int) -> str:
    """Validate a DNS name and return it without a trailing dot."""
    body = name[:-1] if name.endswith(".") else name
    if not body or len(body) > _MAX_DOMAIN_LENGTH:
        raise ValueError(f"invalid domain name on line {lineno}")
    for label in body.split("."):
        if not _LABEL_RE.fullmatch(label):
            raise ValueError(f"invalid domain name on line {lineno}")
    return body


def _parse_domain(args: list[str], lineno: int) -> str:
    if len(args) != 1:
        raise ValueError(f"domain on line {lineno} needs exactly one name")
    return _parse_domain_name(args[0], lineno)


def _parse_integer_option(name: str, value: str, lineno: int) -> int:
    low, high = INTEGER_OPTIONS[name]
    if not _DIGITS_RE.fullmatch(value):
        raise ValueError(f"option {name} on line {lineno} needs an integer value")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(
            f"option {name} on line {lineno} must be between {low} and {high}"
        )
    return number


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf ``text`` into a :class:`ResolvConf`.

    Empty or comment-only input yields a default :class:`ResolvConf`.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if a recognised directive or option is malformed, such as
            an invalid address, an invalid domain name, a missing argument, an
            out-of-range integer, or a flag given a value.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    nameservers: list[str] = []
    domain: str | None = None
    search: tuple[str, ...] = ()
    integers: dict[str, int] = {}
    flags: set[str] = set()
    unknown: set[str] = set()

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw_line)
        if not line:
            continue
        directive, *args = line.split()

        if directive == "nameserver":
            nameservers.append(_parse_nameserver(args, lineno))
        elif directive == "domain":
            domain = _parse_domain(args, lineno)
        elif directive == "search":
            search = tuple(_parse_domain_name(arg, lineno) for arg in args)
        elif directive == "options":
            for token in args:
                name, separator, value = token.partition(":")
                if name in INTEGER_OPTIONS:
                    if not separator:
                        raise ValueError(
                            f"option {name} on line {lineno} needs a value"
                        )
                    integers[name] = _parse_integer_option(name, value, lineno)
                elif name in FLAG_OPTIONS:
                    if separator:
                        raise ValueError(
                            f"option {name} on line {lineno} takes no value"
                        )
                    flags.add(name)
                else:
                    unknown.add(token)

    return ResolvConf(
        nameservers=tuple(nameservers),
        domain=domain,
        search=search,
        attempts=integers.get("attempts"),
        ndots=integers.get("ndots"),
        timeout=integers.get("timeout"),
        flags=tuple(sorted(flags)),
        unknown_options=tuple(sorted(unknown)),
    )
