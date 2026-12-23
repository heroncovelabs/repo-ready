from __future__ import annotations

import ipaddress

import pytest

from repo_ready.cidr_prefix_coalescer_c23p1 import coalesce_cidrs


def test_empty_input_returns_empty_list() -> None:
    assert coalesce_cidrs([]) == []


def test_single_network_is_canonical() -> None:
    assert coalesce_cidrs(["10.1.2.0/24"]) == ["10.1.2.0/24"]


def test_host_bits_are_cleared() -> None:
    assert coalesce_cidrs(["10.0.0.1/8"]) == ["10.0.0.0/8"]


def test_adjacent_halves_merge_into_parent() -> None:
    assert coalesce_cidrs(["10.0.0.0/25", "10.0.0.128/25"]) == ["10.0.0.0/24"]


def test_overlapping_networks_merge() -> None:
    assert coalesce_cidrs(["10.0.0.0/8", "10.1.0.0/16"]) == ["10.0.0.0/8"]


def test_duplicates_collapse() -> None:
    assert coalesce_cidrs(["192.168.0.0/16"] * 3) == ["192.168.0.0/16"]


def test_disjoint_networks_are_kept_sorted() -> None:
    assert coalesce_cidrs(["192.168.0.0/24", "10.0.0.0/24"]) == [
        "10.0.0.0/24",
        "192.168.0.0/24",
    ]


def test_non_aligned_range_splits_minimally() -> None:
    # 10.0.0.1 .. 10.0.0.6 needs /32, /31, /31, /32 style splitting.
    result = coalesce_cidrs(["10.0.0.1/32", "10.0.0.2/31", "10.0.0.4/31", "10.0.0.6/32"])
    assert result == ["10.0.0.1/32", "10.0.0.2/31", "10.0.0.4/31", "10.0.0.6/32"]


def test_adjacent_across_non_power_boundary() -> None:
    # 10.0.0.0/24 + 10.0.1.0/24 + 10.0.2.0/24 -> 10.0.0.0/23 + 10.0.2.0/24
    result = coalesce_cidrs(["10.0.0.0/24", "10.0.1.0/24", "10.0.2.0/24"])
    assert result == ["10.0.0.0/23", "10.0.2.0/24"]


def test_full_ipv4_space_collapses_to_zero_prefix() -> None:
    assert coalesce_cidrs(["0.0.0.0/1", "128.0.0.0/1"]) == ["0.0.0.0/0"]


def test_ipv4_broadcast_edge_does_not_overflow() -> None:
    assert coalesce_cidrs(["255.255.255.255/32", "255.255.255.254/32"]) == [
        "255.255.255.254/31"
    ]


def test_ipv6_adjacent_merge() -> None:
    assert coalesce_cidrs(["2001:db8::/33", "2001:db8:8000::/33"]) == ["2001:db8::/32"]


def test_ipv6_full_space_collapses() -> None:
    assert coalesce_cidrs(["::/1", "8000::/1"]) == ["::/0"]


def test_ipv6_max_address_does_not_overflow() -> None:
    assert coalesce_cidrs(["ffff::/16"]) == ["ffff::/16"]
    assert coalesce_cidrs(["ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff/128"]) == [
        "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff/128"
    ]


def test_ipv4_results_come_before_ipv6() -> None:
    assert coalesce_cidrs(["2001:db8::/32", "10.0.0.0/8"]) == [
        "10.0.0.0/8",
        "2001:db8::/32",
    ]


def test_mixed_versions_are_coalesced_independently() -> None:
    result = coalesce_cidrs(
        ["10.0.0.0/25", "10.0.0.128/25", "::1/128", "::/128"]
    )
    assert result == ["10.0.0.0/24", "::/127"]


def test_accepts_network_objects() -> None:
    nets = [
        ipaddress.ip_network("172.16.0.0/17"),
        ipaddress.IPv4Network("172.16.128.0/17"),
        ipaddress.IPv6Network("fd00::/8"),
    ]
    assert coalesce_cidrs(nets) == ["172.16.0.0/16", "fd00::/8"]


def test_accepts_generator_input() -> None:
    assert coalesce_cidrs(c for c in ["10.0.0.0/24", "10.0.1.0/24"]) == ["10.0.0.0/23"]


def test_result_is_deterministic_regardless_of_input_order() -> None:
    items = ["10.0.3.0/24", "10.0.0.0/24", "10.0.1.0/24", "2001:db8::/64", "2001:db8:0:1::/64"]
    forward = coalesce_cidrs(items)
    backward = coalesce_cidrs(list(reversed(items)))
    assert forward == backward == ["10.0.0.0/23", "10.0.3.0/24", "2001:db8::/63"]


def test_input_list_is_not_mutated() -> None:
    items = ["10.0.1.0/24", "10.0.0.0/24"]
    coalesce_cidrs(items)
    assert items == ["10.0.1.0/24", "10.0.0.0/24"]


def test_idempotent() -> None:
    once = coalesce_cidrs(["10.0.0.0/24", "10.0.1.0/24", "2001:db8::/48"])
    assert coalesce_cidrs(once) == once


@pytest.mark.parametrize(
    "bad",
    ["not-an-ip", "10.0.0.0/33", "10.0.0.0/", "2001:db8::/129", "", "10.0.0.0/-1", "300.1.1.1/8"],
)
def test_invalid_string_raises_value_error(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid CIDR network"):
        coalesce_cidrs([bad])


def test_invalid_item_among_valid_raises() -> None:
    with pytest.raises(ValueError):
        coalesce_cidrs(["10.0.0.0/8", "garbage"])


@pytest.mark.parametrize("bad", [None, 16, b"10.0.0.0/8", ipaddress.ip_address("10.0.0.1"), 1.5])
def test_non_string_non_network_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        coalesce_cidrs([bad])  # type: ignore[list-item]


def test_none_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        coalesce_cidrs(None)  # type: ignore[arg-type]
