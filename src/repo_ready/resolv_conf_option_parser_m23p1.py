"""Parse ``/etc/resolv.conf`` into nameservers, search domains and typed options.

The parser follows the semantics described in resolv.conf(5):

* Lines whose first non-blank character is ``#`` or ``;`` are comments.
* ``nameserver ADDRESS`` lines accumulate in file order.  Addresses are
  validated with :mod:`ipaddress` and normalized (IPv6 is compressed, an
  optional ``%scope`` suffix is kept).
* ``domain`` and ``search`` are mutually exclusive: the last one wins.
  Domains are lower-cased, a trailing dot is dropped and duplicates are
  removed while preserving the first occurrence.
* ``options`` lines accumulate; a later setting overrides an earlier one.
  Integer options are capped at the documented maximum, unknown option
  names are collected (sorted) instead of being applied.
* Other keywords (``sortlist``, vendor extensions) are ignored.

Malformed input raises :class:`ResolvConfError` naming the offending line.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_NDOTS = 1
DEFAULT_TIMEOUT = 5
DEFAULT_ATTEMPTS = 2

# Integer options mapped to their documented upper bound.
INTEGER_OPTION_LIMITS: dict[str, int] = {
    "ndots": 15,
    "timeout": 30,
    "attempts": 5,
}

FLAG_OPTIONS: frozenset[str] = frozenset(
    {
        "debug",
        "edns0",
        "inet6",
        "ip6-bytestring",
        "ip6-dotint",
        "no-aaaa",
        "no-check-names",
        "no-ip6-dotint",
        "no-reload",
        "no-tld-query",
        "rotate",
        "single-request",
        "single-request-reopen",
        "trust-ad",
        "use-vc",
    }
)

_COMMENT_CHARS = ("#", ";")
_MAX_DOMAIN_LENGTH = 253
_LABEL_RE = re.compile(r"^[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?$")


class ResolvConfError(ValueError):
    """Raised when resolv.conf content is malformed."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class ResolverOptions:
    """Typed resolver options with glibc defaults."""

    ndots: int = DEFAULT_NDOTS
    timeout: int = DEFAULT_TIMEOUT
    attempts: int = DEFAULT_ATTEMPTS
    flags: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ResolvConf:
    """The parsed contents of a resolv.conf file."""

    nameservers: tuple[str, ...] = ()
    search: tuple[str, ...] = ()
    options: ResolverOptions = field(default_factory=ResolverOptions)
    unknown_options: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view with deterministically ordered lists."""
        return {
            "nameservers": list(self.nameservers),
            "search": list(self.search),
            "options": {
                "ndots": self.options.ndots,
                "timeout": self.options.timeout,
                "attempts": self.options.attempts,
                "flags": sorted(self.options.flags),
            },
            "unknown_options": list(self.unknown_options),
        }


def normalize_nameserver(value: str) -> str:
    """Validate an IPv4/IPv6 nameserver address and return its canonical form.

    Raises :class:`ValueError` for anything that is not an IP address.
    """
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        raise ValueError(f"invalid nameserver address {value!r}") from None


def normalize_domain(value: str) -> str:
    """Validate a search domain and return it lower-cased without trailing dot.

    Raises :class:`ValueError` for empty names, over-long names or labels with
    characters outside letters, digits, ``-`` and ``_``.
    """
    domain = value.lower()
    if domain.endswith("."):
        domain = domain[:-1]
    if not domain or len(domain) > _MAX_DOMAIN_LENGTH:
        raise ValueError(f"invalid domain {value!r}")
    if not all(_LABEL_RE.match(label) for label in domain.split(".")):
        raise ValueError(f"invalid domain {value!r}")
    return domain


def parse_option(token: str) -> tuple[str, int | bool]:
    """Parse one ``options`` token into ``(name, value)``.

    Flags yield ``(name, True)``; integer options yield their value capped at
    the documented maximum.  Raises :class:`KeyError` for unknown option names
    and :class:`ValueError` for malformed values.
    """
    name, sep, raw_value = token.partition(":")
    if name in INTEGER_OPTION_LIMITS:
        if not sep or not raw_value.isascii() or not raw_value.isdigit():
            raise ValueError(
                f"option {name!r} requires a non-negative integer value"
            )
        return name, min(int(raw_value), INTEGER_OPTION_LIMITS[name])
    if name in FLAG_OPTIONS:
        if sep:
            raise ValueError(f"option {name!r} does not take a value")
        return name, True
    raise KeyError(name)


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf ``text`` into a :class:`ResolvConf`.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`ResolvConfError` for malformed directives.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    nameservers: list[str] = []
    search: list[str] = []
    integers: dict[str, int] = {}
    flags: set[str] = set()
    unknown: set[str] = set()

    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = line.split()
        if not tokens or tokens[0].startswith(_COMMENT_CHARS):
            continue
        keyword, args = tokens[0], tokens[1:]
        try:
            if keyword == "nameserver":
                if len(args) != 1:
                    raise ValueError("nameserver requires exactly one address")
                nameservers.append(normalize_nameserver(args[0]))
            elif keyword == "domain":
                if len(args) != 1:
                    raise ValueError("domain requires exactly one name")
                search = [normalize_domain(args[0])]
            elif keyword == "search":
                if not args:
                    raise ValueError("search requires at least one domain")
                domains = (normalize_domain(arg) for arg in args)
                search = list(dict.fromkeys(domains))
            elif keyword == "options":
                if not args:
                    raise ValueError("options requires at least one option")
                for token in args:
                    try:
                        name, value = parse_option(token)
                    except KeyError:
                        unknown.add(token)
                        continue
                    if isinstance(value, bool):
                        flags.add(name)
                    else:
                        integers[name] = value
        except ValueError as exc:
            raise ResolvConfError(line_number, str(exc)) from None

    options = ResolverOptions(
        ndots=integers.get("ndots", DEFAULT_NDOTS),
        timeout=integers.get("timeout", DEFAULT_TIMEOUT),
        attempts=integers.get("attempts", DEFAULT_ATTEMPTS),
        flags=frozenset(flags),
    )
    return ResolvConf(
        nameservers=tuple(nameservers),
        search=tuple(search),
        options=options,
        unknown_options=tuple(sorted(unknown)),
    )


def load_resolv_conf(path: str | Path) -> ResolvConf:
    """Read and parse the resolv.conf file at ``path`` (decoded as UTF-8)."""
    return parse_resolv_conf(Path(path).read_text(encoding="utf-8"))
