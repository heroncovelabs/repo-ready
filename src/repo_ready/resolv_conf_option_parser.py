"""Parse ``/etc/resolv.conf`` into nameservers, search domains and typed options.

The grammar follows ``resolv.conf(5)``:

* Lines whose first non-blank character is ``#`` or ``;`` are comments, and
  anything after a ``#`` or ``;`` on a directive line is dropped too.
* ``nameserver ADDRESS`` adds an IPv4 or IPv6 address (IPv6 scope ids such as
  ``fe80::1%eth0`` are allowed).  Duplicates are dropped, first one wins.
* ``domain NAME`` and ``search NAME...`` are mutually exclusive: the last
  occurrence of either decides the effective search list.
* ``sortlist ADDRESS[/NETMASK]...`` entries are validated and kept in order.
* ``options OPT...`` accepts boolean flags (``rotate``, ``edns0``...) and
  integer options (``ndots:N``, ``timeout:N``, ``attempts:N``).  Integer values
  above the resolver's cap are clamped to it, matching glibc.  When an option
  is repeated the last value wins.

Invalid input raises :class:`ResolvConfError` carrying the 1-based line
number.  With ``strict=False`` unknown directives and unknown options are
ignored, as the C resolver does, while malformed known entries still raise.
Output is deterministic: nameservers and search domains keep file order,
options are sorted by name.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path

OptionValue = bool | int

# Boolean resolver flags recognised by glibc.
FLAG_OPTIONS = frozenset(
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
# Integer options mapped to the maximum value the resolver honours.
INTEGER_OPTION_CAPS = {"attempts": 5, "ndots": 15, "timeout": 30}

_COMMENT_RE = re.compile(r"[#;].*")
_LABEL_RE = re.compile(r"^[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?$")
_MAX_DOMAIN_LENGTH = 253


class ResolvConfError(ValueError):
    """Raised when resolv.conf content is malformed."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


@dataclass(frozen=True)
class ResolvOption:
    """A single ``options`` entry: a flag (``True``) or an integer value."""

    name: str
    value: OptionValue


@dataclass(frozen=True)
class ResolvConf:
    """The parsed contents of a resolv.conf file."""

    nameservers: tuple[str, ...]
    search: tuple[str, ...]
    sortlist: tuple[str, ...]
    options: tuple[ResolvOption, ...]

    def option(self, name: str) -> OptionValue | None:
        """Return the value of option ``name``, or ``None`` when unset."""
        for entry in self.options:
            if entry.name == name:
                return entry.value
        return None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view with a stable key order."""
        return {
            "nameservers": list(self.nameservers),
            "search": list(self.search),
            "sortlist": list(self.sortlist),
            "options": {entry.name: entry.value for entry in self.options},
        }


def _parse_nameserver(line_number: int, args: list[str]) -> str:
    if len(args) != 1:
        raise ResolvConfError(
            line_number, f"nameserver expects 1 address, got {len(args)}"
        )
    try:
        return str(ipaddress.ip_address(args[0]))
    except ValueError:
        raise ResolvConfError(
            line_number, f"invalid nameserver address {args[0]!r}"
        ) from None


def _parse_domain(line_number: int, raw: str) -> str:
    name = raw.lower()
    if name.endswith("."):
        name = name[:-1]
    labels = name.split(".")
    if (
        not name
        or len(name) > _MAX_DOMAIN_LENGTH
        or not all(_LABEL_RE.match(label) for label in labels)
    ):
        raise ResolvConfError(line_number, f"invalid domain name {raw!r}")
    return name


def _parse_sortlist_entry(line_number: int, raw: str) -> str:
    try:
        if "/" in raw:
            return str(ipaddress.ip_network(raw, strict=False))
        return str(ipaddress.ip_address(raw))
    except ValueError:
        raise ResolvConfError(
            line_number, f"invalid sortlist entry {raw!r}"
        ) from None


def _parse_option(
    line_number: int, raw: str, *, strict: bool
) -> ResolvOption | None:
    name, sep, value = raw.partition(":")
    if name in FLAG_OPTIONS:
        if sep:
            raise ResolvConfError(
                line_number, f"option {name!r} does not take a value"
            )
        return ResolvOption(name, True)
    if name in INTEGER_OPTION_CAPS:
        if not sep or not value.isascii() or not value.isdigit():
            raise ResolvConfError(
                line_number,
                f"option {name!r} requires a non-negative integer value",
            )
        return ResolvOption(name, min(int(value), INTEGER_OPTION_CAPS[name]))
    if strict:
        raise ResolvConfError(line_number, f"unknown option {name!r}")
    return None


def parse_resolv_conf(text: str, *, strict: bool = True) -> ResolvConf:
    """Parse resolv.conf ``text`` into a :class:`ResolvConf`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    nameservers: list[str] = []
    search: list[str] = []
    sortlist: list[str] = []
    options: dict[str, OptionValue] = {}

    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", line).split()
        if not tokens:
            continue
        keyword, args = tokens[0], tokens[1:]
        if keyword == "nameserver":
            address = _parse_nameserver(line_number, args)
            if address not in nameservers:
                nameservers.append(address)
            continue
        if keyword not in {"domain", "search", "sortlist", "options"}:
            if strict:
                raise ResolvConfError(
                    line_number, f"unknown directive {keyword!r}"
                )
            continue
        if not args:
            raise ResolvConfError(
                line_number, f"{keyword} requires at least one value"
            )
        if keyword == "domain":
            if len(args) != 1:
                raise ResolvConfError(
                    line_number, f"domain expects 1 name, got {len(args)}"
                )
            search = [_parse_domain(line_number, args[0])]
        elif keyword == "search":
            search = []
            for arg in args:
                domain = _parse_domain(line_number, arg)
                if domain not in search:
                    search.append(domain)
        elif keyword == "sortlist":
            sortlist = [_parse_sortlist_entry(line_number, arg) for arg in args]
        else:
            for arg in args:
                option = _parse_option(line_number, arg, strict=strict)
                if option is not None:
                    options[option.name] = option.value

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=tuple(search),
        sortlist=tuple(sortlist),
        options=tuple(
            ResolvOption(name, options[name]) for name in sorted(options)
        ),
    )


def load_resolv_conf(path: str | Path, *, strict: bool = True) -> ResolvConf:
    """Read and parse the resolv.conf file at ``path`` (UTF-8)."""
    return parse_resolv_conf(
        Path(path).read_text(encoding="utf-8"), strict=strict
    )
