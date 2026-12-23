"""Coalesce IPv4 and IPv6 CIDR networks into minimal canonical prefix lists.

:func:`coalesce_networks` merges overlapping, nested and adjacent networks
into the smallest equivalent set of prefixes.  The result is sorted with every
IPv4 network before every IPv6 network, and by address then prefix length
within each family, so equal inputs always produce identical output regardless
of order or duplicates.  :func:`coalesce_cidrs` returns the same result as
canonical CIDR strings (``"10.0.0.0/23"``, ``"2001:db8::/32"``).

Inputs may be CIDR strings, bare addresses (treated as ``/32`` or ``/128``) or
:mod:`ipaddress` network objects.  With ``strict=True`` (the default) a string
with host bits set, such as ``"10.0.0.1/24"``, is rejected; with
``strict=False`` the host bits are masked off.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from typing import Union

IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
NetworkLike = Union[str, ipaddress.IPv4Network, ipaddress.IPv6Network]


class CidrCoalesceError(ValueError):
    """Raised when an input cannot be interpreted as a CIDR network."""


def parse_network(value: NetworkLike, *, strict: bool = True) -> IPNetwork:
    """Return ``value`` as an IPv4 or IPv6 network object.

    Raises :class:`TypeError` for unsupported types and
    :class:`CidrCoalesceError` for malformed strings or, when ``strict`` is
    true, strings with host bits set.
    """
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise TypeError(
            f"expected a CIDR string or ip network, got {type(value).__name__}"
        )
    text = value.strip()
    if not text:
        raise CidrCoalesceError("empty network string")
    try:
        return ipaddress.ip_network(text, strict=strict)
    except ValueError as exc:
        raise CidrCoalesceError(f"invalid CIDR network {value!r}: {exc}") from exc


def coalesce_networks(
    values: Iterable[NetworkLike], *, strict: bool = True
) -> list[IPNetwork]:
    """Merge ``values`` into a minimal sorted list of networks.

    IPv4 networks are listed before IPv6 networks; each family is sorted by
    network address and prefix length.
    """
    if isinstance(values, (str, bytes)):
        raise TypeError("expected an iterable of networks, not a single string")
    ipv4: list[ipaddress.IPv4Network] = []
    ipv6: list[ipaddress.IPv6Network] = []
    for value in values:
        network = parse_network(value, strict=strict)
        if isinstance(network, ipaddress.IPv4Network):
            ipv4.append(network)
        else:
            ipv6.append(network)
    merged: list[IPNetwork] = []
    merged.extend(sorted(ipaddress.collapse_addresses(ipv4)))
    merged.extend(sorted(ipaddress.collapse_addresses(ipv6)))
    return merged


def coalesce_cidrs(values: Iterable[NetworkLike], *, strict: bool = True) -> list[str]:
    """Return :func:`coalesce_networks` as canonical CIDR strings."""
    networks = coalesce_networks(values, strict=strict)
    return [network.with_prefixlen for network in networks]
