"""Merge adjacent and overlapping IPv4/IPv6 CIDR networks into minimal prefixes.

:func:`coalesce_cidrs` returns the minimal canonical list: IPv4 networks first,
then IPv6, each sorted by address and prefix length.  Inputs are validated
strictly: host bits must be zero, and anything that is not a CIDR string or an
``ipaddress`` network raises :class:`CidrCoalesceError`.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class CidrCoalesceError(ValueError):
    """Raised for malformed CIDR input."""


def parse_cidr(value: str | IPNetwork) -> IPNetwork:
    """Parse one CIDR string (or pass through a network); raise on bad input."""
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise CidrCoalesceError(f"CIDR must be a string or network, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise CidrCoalesceError("empty CIDR entry")
    if "/" not in text:
        raise CidrCoalesceError(f"missing prefix length: {value!r}")
    try:
        return ipaddress.ip_network(text, strict=True)
    except ValueError as exc:
        raise CidrCoalesceError(f"invalid CIDR {value!r}: {exc}") from exc


def coalesce_networks(values: Iterable[str | IPNetwork]) -> list[IPNetwork]:
    """Return the minimal sorted network list (IPv4 first, then IPv6)."""
    if isinstance(values, (str, bytes)):
        raise CidrCoalesceError("expected an iterable of CIDRs, not a single string")
    v4: list[ipaddress.IPv4Network] = []
    v6: list[ipaddress.IPv6Network] = []
    for item in values:
        net = parse_cidr(item)
        if isinstance(net, ipaddress.IPv4Network):
            v4.append(net)
        else:
            v6.append(net)
    result: list[IPNetwork] = []
    result.extend(sorted(ipaddress.collapse_addresses(v4), key=_key))
    result.extend(sorted(ipaddress.collapse_addresses(v6), key=_key))
    return result


def coalesce_cidrs(values: Iterable[str | IPNetwork]) -> list[str]:
    """Return the minimal sorted CIDR strings for ``values``."""
    return [str(net) for net in coalesce_networks(values)]


def _key(net: IPNetwork) -> tuple[int, int]:
    return int(net.network_address), net.prefixlen
