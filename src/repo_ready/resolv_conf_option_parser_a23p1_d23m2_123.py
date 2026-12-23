"""Deterministic parser for /etc/resolv.conf content (fail-closed)."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ResolvConf", "ResolvConfError", "parse_resolv_conf", "parse_resolv_conf_file"]

INT_OPTIONS = ("ndots", "timeout", "attempts")
FLAG_OPTIONS = frozenset(
    {
        "debug",
        "rotate",
        "no-check-names",
        "inet6",
        "ip6-bytestring",
        "ip6-dotint",
        "no-ip6-dotint",
        "edns0",
        "single-request",
        "single-request-reopen",
        "no-tld-query",
        "use-vc",
        "no-reload",
        "trust-ad",
    }
)
MAX_SEARCH_DOMAINS = 6
_LABEL = re.compile(r"^[A-Za-z0-9_]([A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$")


class ResolvConfError(ValueError):
    """Raised for any unrecognised or malformed resolv.conf input."""


@dataclass(frozen=True)
class ResolvConf:
    nameservers: tuple[str, ...] = ()
    search: tuple[str, ...] = ()
    domain: str | None = None
    sortlist: tuple[str, ...] = ()
    int_options: tuple[tuple[str, int], ...] = ()
    flags: tuple[str, ...] = ()

    def option(self, name: str) -> int | None:
        for key, value in self.int_options:
            if key == name:
                return value
        return None


def _err(lineno: int, msg: str) -> ResolvConfError:
    return ResolvConfError(f"line {lineno}: {msg}")


def _check_domain(value: str, lineno: int) -> str:
    name = value[:-1] if value.endswith(".") and len(value) > 1 else value
    if value == "." :
        return value
    if not name or len(name) > 253:
        raise _err(lineno, f"invalid domain: {value!r}")
    for label in name.split("."):
        if not _LABEL.match(label):
            raise _err(lineno, f"invalid domain: {value!r}")
    return value.lower()


def _strip_comment(line: str) -> str:
    for i, ch in enumerate(line):
        if ch in "#;":
            return line[:i]
    return line


def parse_resolv_conf(text: str) -> ResolvConf:
    """Parse resolv.conf text. Unknown or malformed input raises ResolvConfError."""
    if not isinstance(text, str):
        raise ResolvConfError("input must be str")
    nameservers: list[str] = []
    search: list[str] = []
    domain: str | None = None
    sortlist: list[str] = []
    ints: dict[str, int] = {}
    flags: set[str] = set()

    for lineno, raw in enumerate(text.splitlines(), start=1):
        parts = _strip_comment(raw).split()
        if not parts:
            continue
        key, args = parts[0], parts[1:]
        if key == "nameserver":
            if len(args) != 1:
                raise _err(lineno, "nameserver requires exactly one address")
            try:
                addr = ipaddress.ip_address(args[0])
            except ValueError:
                raise _err(lineno, f"invalid nameserver address: {args[0]!r}") from None
            nameservers.append(str(addr))
        elif key == "search":
            if not args:
                raise _err(lineno, "search requires at least one domain")
            search = [_check_domain(a, lineno) for a in args]
            if len(search) > MAX_SEARCH_DOMAINS:
                raise _err(lineno, f"more than {MAX_SEARCH_DOMAINS} search domains")
        elif key == "domain":
            if len(args) != 1:
                raise _err(lineno, "domain requires exactly one name")
            domain = _check_domain(args[0], lineno)
        elif key == "sortlist":
            if not args:
                raise _err(lineno, "sortlist requires at least one entry")
            for a in args:
                net, sep, mask = a.partition("/")
                try:
                    ipaddress.IPv4Address(net)
                    if sep:
                        ipaddress.IPv4Address(mask)
                except ValueError:
                    raise _err(lineno, f"invalid sortlist entry: {a!r}") from None
                sortlist.append(a)
        elif key == "options":
            if not args:
                raise _err(lineno, "options requires at least one option")
            for a in args:
                name, sep, val = a.partition(":")
                if name in INT_OPTIONS:
                    if not sep or not val.isascii() or not val.isdigit():
                        raise _err(lineno, f"option {name} needs a non-negative integer")
                    ints[name] = int(val)
                elif name in FLAG_OPTIONS and not sep:
                    flags.add(name)
                else:
                    raise _err(lineno, f"unknown or malformed option: {a!r}")
        else:
            raise _err(lineno, f"unknown directive: {key!r}")

    return ResolvConf(
        nameservers=tuple(nameservers),
        search=tuple(search),
        domain=domain,
        sortlist=tuple(sortlist),
        int_options=tuple(sorted(ints.items())),
        flags=tuple(sorted(flags)),
    )


def parse_resolv_conf_file(path: str | Path) -> ResolvConf:
    """Read and parse a resolv.conf file; unreadable files raise ResolvConfError."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ResolvConfError(f"cannot read {str(path)!r}: {exc}") from exc
    return parse_resolv_conf(text)
