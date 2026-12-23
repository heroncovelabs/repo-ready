"""Parse ``/etc/resolv.conf`` files into a deterministic, typed structure.

The parser follows the semantics documented in ``resolv.conf(5)``:

* ``nameserver`` lines each carry exactly one IPv4 or IPv6 address; they are
  kept in file order with duplicates dropped.
* ``domain`` and ``search`` are mutually exclusive and the last instance
  wins; ``domain example.com`` is equivalent to ``search example.com``.
  Domains are lower-cased and a single trailing dot is removed.
* ``options`` tokens are typed: integer options (``ndots:n``, ``timeout:n``,
  ``attempts:n``) become ``int`` values capped at the documented maximum,
  flags (``rotate``, ``edns0``, ...) become ``True``.  When an option is
  repeated the last value wins.  Options are returned sorted by name.
* ``sortlist`` is accepted but not modelled.

Lines whose first non-blank character is ``#`` or ``;`` are comments.
Anything else that cannot be interpreted (unknown keywords or options,
missing or malformed values, invalid addresses or domains) raises
:class:`ResolvConfError` naming the offending line.
"""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass, field

# Integer options mapped to the maximum value the resolver honours.
INTEGER_OPTIONS: dict[str, int] = {"attempts": 5, "ndots": 15, "timeout": 30}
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
    """Raised when resolv.conf content cannot be parsed."""


@dataclass(frozen=True)
class ResolvConf:
    """The parsed content of a resolv.conf file."""

    nameservers: tuple[str, ...] = ()
    search: tuple[str, ...] = ()
    options: dict[str, int | bool] = field(default_factory=dict)


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf ``text`` and return a :class:`ResolvConf`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    nameservers: list[str] = []
    search: list[str] = []
    options: dict[str, int | bool] = {}

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(_COMMENT_CHARS):
            continue
        keyword, *args = line.split()
        if keyword != "sortlist" and not args:
            raise ResolvConfError(f"line {lineno}: {keyword!r} requires a value")

        if keyword == "nameserver":
            if len(args) != 1:
                raise ResolvConfError(
                    f"line {lineno}: nameserver takes exactly one address"
                )
            address = _parse_address(args[0], lineno)
            if address not in nameservers:
                nameservers.append(address)
        elif keyword == "domain":
            if len(args) != 1:
                raise ResolvConfError(
                    f"line {lineno}: domain takes exactly one name"
                )
            search = [_parse_domain(args[0], lineno)]
        elif keyword == "search":
            search = []
            for arg in args:
                domain = _parse_domain(arg, lineno)
                if domain not in search:
                    search.append(domain)
        elif keyword == "options":
            for arg in args:
                name, value = _parse_option(arg, lineno)
                options[name] = value
        elif keyword != "sortlist":
            raise ResolvConfError(f"line {lineno}: unknown keyword {keyword!r}")

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=tuple(search),
        options=dict(sorted(options.items())),
    )


def load_resolv_conf(path: str | os.PathLike[str]) -> ResolvConf:
    """Read and parse the resolv.conf file at ``path`` (UTF-8)."""
    with open(path, encoding="utf-8") as handle:
        return parse_resolv_conf(handle.read())


def _parse_address(value: str, lineno: int) -> str:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        raise ResolvConfError(
            f"line {lineno}: invalid nameserver address {value!r}"
        ) from None


def _parse_domain(value: str, lineno: int) -> str:
    domain = value.lower()
    if domain.endswith("."):
        domain = domain[:-1]
    labels = domain.split(".")
    if (
        not domain
        or len(domain) > _MAX_DOMAIN_LENGTH
        or not all(_LABEL_RE.match(label) for label in labels)
    ):
        raise ResolvConfError(f"line {lineno}: invalid domain {value!r}")
    return domain


def _parse_option(token: str, lineno: int) -> tuple[str, int | bool]:
    name, sep, raw_value = token.partition(":")
    if name in INTEGER_OPTIONS:
        if not sep or not raw_value.isascii() or not raw_value.isdigit():
            raise ResolvConfError(
                f"line {lineno}: option {name!r} requires a non-negative "
                f"integer value, got {token!r}"
            )
        return name, min(int(raw_value), INTEGER_OPTIONS[name])
    if name in FLAG_OPTIONS:
        if sep:
            raise ResolvConfError(
                f"line {lineno}: option {name!r} does not take a value"
            )
        return name, True
    raise ResolvConfError(f"line {lineno}: unknown option {token!r}")
