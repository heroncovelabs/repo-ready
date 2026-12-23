"""Parse ``/etc/resolv.conf`` text into a deterministic, typed structure.

Parsing is fail-closed: unknown directives, unknown options, malformed
values and empty items raise :class:`ResolvConfError`.  Comment lines start
with ``#`` or ``;``.  As in glibc, ``search`` and ``domain`` override each
other and the last one wins.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

__all__ = [
    "ResolvConf",
    "ResolvConfError",
    "parse_resolv_conf",
    "parse_resolv_conf_file",
]

MAX_SEARCH_DOMAINS = 6
MAX_SEARCH_LENGTH = 256

_INT_OPTIONS: dict[str, tuple[int, int]] = {
    "ndots": (0, 15),
    "timeout": (0, 30),
    "attempts": (0, 5),
}
_FLAG_OPTIONS = frozenset(
    {
        "debug",
        "edns0",
        "inet6",
        "ip6-bytestring",
        "ip6-dotint",
        "no-aaaa",
        "no-check-names",
        "no-ip6-dotint",
        "no-tld-query",
        "rotate",
        "single-request",
        "single-request-reopen",
        "trust-ad",
        "use-vc",
    }
)
_LABEL_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$")


class ResolvConfError(ValueError):
    """Raised for invalid resolv.conf input."""


@dataclass(frozen=True)
class ResolvConf:
    """Parsed resolver configuration."""

    nameservers: tuple[str, ...]
    search: tuple[str, ...]
    sortlist: tuple[str, ...]
    int_options: tuple[tuple[str, int], ...]
    flags: tuple[str, ...]

    def option(self, name: str) -> int | None:
        """Return the integer value of option ``name`` or None."""
        for key, value in self.int_options:
            if key == name:
                return value
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "nameservers": list(self.nameservers),
            "search": list(self.search),
            "sortlist": list(self.sortlist),
            "options": {
                "flags": list(self.flags),
                "values": dict(self.int_options),
            },
        }


def _err(lineno: int, msg: str) -> ResolvConfError:
    return ResolvConfError(f"line {lineno}: {msg}")


def _check_domain(lineno: int, name: str) -> str:
    host = name[:-1] if name.endswith(".") and len(name) > 1 else name
    if host == ".":
        return "."
    if not host or len(host) > 253:
        raise _err(lineno, f"invalid domain {name!r}")
    for label in host.split("."):
        if not _LABEL_RE.match(label):
            raise _err(lineno, f"invalid domain {name!r}")
    return name.lower()


def _parse_nameserver(lineno: int, args: list[str]) -> str:
    if len(args) != 1:
        raise _err(lineno, "nameserver requires exactly one address")
    text = args[0]
    zone = ""
    if "%" in text:
        text, _, zone = text.partition("%")
        if not zone:
            raise _err(lineno, f"invalid nameserver {args[0]!r}")
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        raise _err(lineno, f"invalid nameserver {args[0]!r}") from None
    if zone and addr.version != 6:
        raise _err(lineno, f"invalid nameserver {args[0]!r}")
    return str(addr) + (f"%{zone}" if zone else "")


def _parse_sortlist(lineno: int, args: list[str]) -> list[str]:
    if not args:
        raise _err(lineno, "sortlist requires at least one entry")
    out: list[str] = []
    for item in args:
        addr, sep, mask = item.partition("/")
        try:
            ip = ipaddress.IPv4Address(addr)
            if sep:
                if not mask:
                    raise ValueError(mask)
                net = ipaddress.IPv4Address(mask) if "." in mask else None
                if net is None:
                    ipaddress.IPv4Network(f"{addr}/{mask}", strict=False)
        except ValueError:
            raise _err(lineno, f"invalid sortlist entry {item!r}") from None
        out.append(f"{ip}/{mask}" if sep else str(ip))
    return out


def _parse_option(
    lineno: int, token: str, ints: dict[str, int], flags: set[str]
) -> None:
    name, sep, value = token.partition(":")
    if name in _INT_OPTIONS:
        low, high = _INT_OPTIONS[name]
        if not sep or not value.isascii() or not value.isdigit():
            raise _err(lineno, f"option {name} requires an integer value")
        number = int(value)
        if not low <= number <= high:
            raise _err(lineno, f"option {name} must be between {low} and {high}")
        ints[name] = number
    elif name in _FLAG_OPTIONS:
        if sep:
            raise _err(lineno, f"option {name} takes no value")
        flags.add(name)
    else:
        raise _err(lineno, f"unknown option {token!r}")


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf ``text``; raise :class:`ResolvConfError` if invalid."""
    if not isinstance(text, str):
        raise ResolvConfError("resolv.conf content must be str")
    nameservers: list[str] = []
    search: list[str] = []
    sortlist: list[str] = []
    ints: dict[str, int] = {}
    flags: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        parts = line.split()
        key, args = parts[0].lower(), parts[1:]
        if key == "nameserver":
            ns = _parse_nameserver(lineno, args)
            if ns not in nameservers:
                nameservers.append(ns)
        elif key in ("search", "domain"):
            if not args or (key == "domain" and len(args) != 1):
                raise _err(lineno, f"{key} has invalid argument count")
            domains: list[str] = []
            for arg in args:
                dom = _check_domain(lineno, arg)
                if dom not in domains:
                    domains.append(dom)
            if len(domains) > MAX_SEARCH_DOMAINS:
                raise _err(lineno, f"more than {MAX_SEARCH_DOMAINS} search domains")
            if len(" ".join(domains)) > MAX_SEARCH_LENGTH:
                raise _err(lineno, "search list too long")
            search = domains
        elif key == "sortlist":
            sortlist.extend(_parse_sortlist(lineno, args))
        elif key == "options":
            if not args:
                raise _err(lineno, "options requires at least one option")
            for token in args:
                _parse_option(lineno, token, ints, flags)
        else:
            raise _err(lineno, f"unknown directive {parts[0]!r}")
    return ResolvConf(
        nameservers=tuple(nameservers),
        search=tuple(search),
        sortlist=tuple(sortlist),
        int_options=tuple(sorted(ints.items())),
        flags=tuple(sorted(flags)),
    )


def parse_resolv_conf_file(path: str) -> ResolvConf:
    """Read and parse the file at ``path``."""
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise ResolvConfError(f"cannot read {path}: {exc}") from exc
    return parse_resolv_conf(text)
