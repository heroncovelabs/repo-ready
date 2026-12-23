"""Parse resolv.conf text into a typed, deterministic structure.

Supported directives:

* ``nameserver <ip>``: exactly one IPv4 or IPv6 address per line. Addresses are
  stored in their normalised form, in file order.
* ``search <domain> [<domain> ...]``: replaces the search list. Stored lowercased,
  without a trailing dot.
* ``domain <domain>``: sets the local domain and, as glibc does, the search list
  becomes that single domain. Whichever of ``search`` and ``domain`` appears last wins.
* ``options <opt> [<opt> ...]``: typed options. Numeric options (``ndots``,
  ``timeout``, ``attempts``) take a range-checked integer; flag options take no
  value. Unrecognised option names are kept verbatim in ``unknown_options``
  because glibc ignores them.

Comments start with ``#`` or ``;`` and run to the end of the line. Blank lines are
ignored. Unknown directives and malformed values raise :class:`ResolvConfError`
with the 1-based line number.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FLAG_OPTIONS",
    "NUMERIC_OPTION_RANGES",
    "ResolvConf",
    "ResolvConfError",
    "parse_resolv_conf",
    "read_resolv_conf",
]

NUMERIC_OPTION_RANGES: dict[str, tuple[int, int]] = {
    "ndots": (0, 15),
    "timeout": (1, 30),
    "attempts": (1, 5),
}

FLAG_OPTIONS: frozenset[str] = frozenset(
    {
        "edns0",
        "inet6",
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
_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_DIGITS_RE = re.compile(r"[0-9]+")


class ResolvConfError(ValueError):
    """Raised when resolv.conf content is malformed."""

    def __init__(self, line_no: int, message: str) -> None:
        super().__init__(f"line {line_no}: {message}")
        self.line_no = line_no


@dataclass(frozen=True)
class ResolvConf:
    """Typed view of a parsed resolv.conf. ``None`` means the option was not set."""

    nameservers: tuple[str, ...] = ()
    search: tuple[str, ...] = ()
    domain: str | None = None
    ndots: int | None = None
    timeout: int | None = None
    attempts: int | None = None
    flags: frozenset[str] = frozenset()
    unknown_options: tuple[str, ...] = ()


def _tokenize(line: str) -> list[str]:
    tokens: list[str] = []
    for token in line.split():
        if token[0] in "#;":
            break
        tokens.append(token)
    return tokens


def _normalise_hostname(value: str) -> str | None:
    name = value.lower()
    if name.endswith("."):
        name = name[:-1]
    if not name or len(name) > _MAX_DOMAIN_LENGTH:
        return None
    if all(_LABEL_RE.fullmatch(label) for label in name.split(".")):
        return name
    return None


def _parse_nameserver(args: list[str], line_no: int) -> str:
    if len(args) != 1:
        raise ResolvConfError(line_no, "nameserver takes exactly one address")
    try:
        return str(ipaddress.ip_address(args[0]))
    except ValueError:
        raise ResolvConfError(line_no, f"invalid nameserver address {args[0]!r}") from None


def _parse_domains(args: list[str], line_no: int) -> tuple[str, ...]:
    domains: list[str] = []
    for arg in args:
        name = _normalise_hostname(arg)
        if name is None:
            raise ResolvConfError(line_no, f"invalid domain name {arg!r}")
        domains.append(name)
    return tuple(domains)


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf ``text`` into a :class:`ResolvConf`.

    Raises ``TypeError`` if ``text`` is not a string and :class:`ResolvConfError`
    for malformed content. Empty text yields an empty configuration.
    """
    if not isinstance(text, str):
        raise TypeError("resolv.conf text must be a str")

    nameservers: list[str] = []
    search: tuple[str, ...] = ()
    domain: str | None = None
    numeric: dict[str, int] = {}
    flags: set[str] = set()
    unknown: list[str] = []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        tokens = _tokenize(raw)
        if not tokens:
            continue
        directive, args = tokens[0], tokens[1:]

        if directive == "nameserver":
            nameservers.append(_parse_nameserver(args, line_no))
        elif directive == "search":
            if not args:
                raise ResolvConfError(line_no, "search requires at least one domain")
            search = _parse_domains(args, line_no)
            domain = None
        elif directive == "domain":
            if len(args) != 1:
                raise ResolvConfError(line_no, "domain takes exactly one name")
            (name,) = _parse_domains(args, line_no)
            domain = name
            search = (name,)
        elif directive == "options":
            for arg in args:
                name, sep, value = arg.partition(":")
                if name in NUMERIC_OPTION_RANGES:
                    low, high = NUMERIC_OPTION_RANGES[name]
                    if not sep or not _DIGITS_RE.fullmatch(value):
                        raise ResolvConfError(line_no, f"option {name!r} needs an integer value")
                    number = int(value)
                    if not low <= number <= high:
                        raise ResolvConfError(
                            line_no, f"option {name!r} must be in {low}..{high}, got {number}"
                        )
                    numeric[name] = number
                elif name in FLAG_OPTIONS:
                    if sep:
                        raise ResolvConfError(line_no, f"option {name!r} takes no value")
                    flags.add(name)
                else:
                    unknown.append(arg)
        else:
            raise ResolvConfError(line_no, f"unknown directive {directive!r}")

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=search,
        domain=domain,
        ndots=numeric.get("ndots"),
        timeout=numeric.get("timeout"),
        attempts=numeric.get("attempts"),
        flags=frozenset(flags),
        unknown_options=tuple(unknown),
    )


def read_resolv_conf(path: str | Path) -> ResolvConf:
    """Read the file at ``path`` as UTF-8 and parse it. OSError propagates."""
    return parse_resolv_conf(Path(path).read_text(encoding="utf-8"))
