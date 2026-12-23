"""Tests for repo_ready.cidr_prefix_coalescer_a23p1."""

from __future__ import annotations

import dataclasses
import ipaddress
import unittest

from repo_ready.cidr_prefix_coalescer_a23p1 import (
    CidrCoalesceError,
    CoalescedPrefixes,
    coalesce_by_family,
    coalesce_prefixes,
    parse_prefix,
)


class TestParsePrefix(unittest.TestCase):
    def test_parses_ipv4_and_ipv6_strings(self) -> None:
        self.assertEqual(parse_prefix("10.0.0.0/8"), ipaddress.ip_network("10.0.0.0/8"))
        self.assertEqual(
            parse_prefix("2001:db8::/32"), ipaddress.ip_network("2001:db8::/32")
        )

    def test_strips_whitespace(self) -> None:
        self.assertEqual(
            parse_prefix("  192.0.2.0/24\n"), ipaddress.ip_network("192.0.2.0/24")
        )

    def test_bare_address_is_host_prefix(self) -> None:
        self.assertEqual(str(parse_prefix("192.0.2.7")), "192.0.2.7/32")
        self.assertEqual(str(parse_prefix("2001:db8::1")), "2001:db8::1/128")

    def test_network_objects_pass_through(self) -> None:
        net = ipaddress.IPv6Network("2001:db8::/48")
        self.assertIs(parse_prefix(net), net)

    def test_host_bits_rejected_when_strict(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, "10.0.0.1/24"):
            parse_prefix("10.0.0.1/24")

    def test_host_bits_masked_when_not_strict(self) -> None:
        self.assertEqual(str(parse_prefix("10.0.0.1/24", strict=False)), "10.0.0.0/24")

    def test_invalid_strings_rejected(self) -> None:
        for bad in ["", "   ", "not-an-ip", "10.0.0.0/33", "300.1.1.1/8",
                    "2001:db8::/129", "10.0.0.0/-1", "10.0.0/24/8"]:
            with self.subTest(bad=bad):
                with self.assertRaises(CidrCoalesceError):
                    parse_prefix(bad)

    def test_unsupported_types_rejected(self) -> None:
        for bad in [None, 167772160, 1.5, b"10.0.0.0/8", True,
                    ipaddress.ip_address("10.0.0.1")]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CidrCoalesceError, "unsupported prefix type"):
                    parse_prefix(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CidrCoalesceError, ValueError))


class TestCoalescePrefixes(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(coalesce_prefixes([]), [])

    def test_single_prefix_unchanged(self) -> None:
        self.assertEqual(coalesce_prefixes(["192.0.2.0/24"]), ["192.0.2.0/24"])

    def test_merges_adjacent_ipv4_siblings(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["10.0.0.0/25", "10.0.0.128/25"]), ["10.0.0.0/24"]
        )

    def test_merges_chain_of_adjacent_prefixes(self) -> None:
        prefixes = ["10.0.0.0/26", "10.0.0.64/26", "10.0.0.128/26", "10.0.0.192/26"]
        self.assertEqual(coalesce_prefixes(prefixes), ["10.0.0.0/24"])

    def test_adjacent_but_not_aligned_stays_split(self) -> None:
        # 10.0.1.0/24 + 10.0.2.0/24 are contiguous but cannot form one /23.
        self.assertEqual(
            coalesce_prefixes(["10.0.2.0/24", "10.0.1.0/24"]),
            ["10.0.1.0/24", "10.0.2.0/24"],
        )

    def test_contiguous_range_splits_into_minimal_prefixes(self) -> None:
        prefixes = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
        self.assertEqual(coalesce_prefixes(prefixes), ["10.0.1.0/24", "10.0.2.0/23"])

    def test_overlapping_prefix_absorbed(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["10.1.2.0/24", "10.0.0.0/8", "10.200.0.0/16"]),
            ["10.0.0.0/8"],
        )

    def test_duplicates_removed(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["192.0.2.0/24", "192.0.2.0/24", " 192.0.2.0/24 "]),
            ["192.0.2.0/24"],
        )

    def test_host_routes_merge(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["192.0.2.0", "192.0.2.1", "192.0.2.2", "192.0.2.3"]),
            ["192.0.2.0/30"],
        )

    def test_full_ipv4_space(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["0.0.0.0/1", "128.0.0.0/1"]), ["0.0.0.0/0"]
        )

    def test_ipv6_merge_and_canonical_form(self) -> None:
        prefixes = ["2001:0DB8:0000::/33", "2001:db8:8000::/33", "2001:db8::/48"]
        self.assertEqual(coalesce_prefixes(prefixes), ["2001:db8::/32"])

    def test_full_ipv6_space(self) -> None:
        self.assertEqual(coalesce_prefixes(["::/1", "8000::/1"]), ["::/0"])

    def test_mixed_families_ipv4_first_and_sorted(self) -> None:
        prefixes = [
            "2001:db8:1::/48",
            "198.51.100.0/24",
            "2001:db8::/48",
            "10.0.0.0/8",
            "fe80::/10",
            "10.0.0.0/16",
        ]
        self.assertEqual(
            coalesce_prefixes(prefixes),
            ["10.0.0.0/8", "198.51.100.0/24", "2001:db8::/47", "fe80::/10"],
        )

    def test_ipv4_mapped_ipv6_kept_in_ipv6_family(self) -> None:
        result = coalesce_by_family(["::ffff:10.0.0.0/120", "10.0.0.0/24"])
        self.assertEqual(result.ipv4, (ipaddress.IPv4Network("10.0.0.0/24"),))
        self.assertEqual(result.ipv6, (ipaddress.IPv6Network("::ffff:a00:0/120"),))

    def test_output_is_order_independent(self) -> None:
        prefixes = [
            "10.0.0.128/25", "2001:db8::/33", "10.0.0.0/25",
            "172.16.0.0/12", "2001:db8:8000::/33", "192.0.2.5",
        ]
        expected = coalesce_prefixes(prefixes)
        self.assertEqual(coalesce_prefixes(list(reversed(prefixes))), expected)
        self.assertEqual(coalesce_prefixes(sorted(prefixes)), expected)
        self.assertEqual(
            expected,
            ["10.0.0.0/24", "172.16.0.0/12", "192.0.2.5/32", "2001:db8::/32"],
        )

    def test_idempotent(self) -> None:
        once = coalesce_prefixes(["10.0.0.0/25", "10.0.0.128/25", "10.0.2.0/24"])
        self.assertEqual(coalesce_prefixes(once), once)

    def test_accepts_generators_and_network_objects(self) -> None:
        nets = (ipaddress.ip_network(f"10.0.{i}.0/24") for i in range(4))
        self.assertEqual(coalesce_prefixes(nets), ["10.0.0.0/22"])

    def test_non_strict_masks_host_bits_before_merging(self) -> None:
        self.assertEqual(
            coalesce_prefixes(["10.0.0.5/25", "10.0.0.200/25"], strict=False),
            ["10.0.0.0/24"],
        )

    def test_strict_rejects_host_bits(self) -> None:
        with self.assertRaises(CidrCoalesceError):
            coalesce_prefixes(["10.0.0.0/24", "10.0.0.5/25"])

    def test_invalid_entry_aborts(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, "bogus"):
            coalesce_prefixes(["10.0.0.0/8", "bogus"])

    def test_bare_string_rejected_as_iterable(self) -> None:
        for bad in ["10.0.0.0/8", b"10.0.0.0/8"]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CidrCoalesceError, "not a string"):
                    coalesce_prefixes(bad)  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            coalesce_prefixes(42)  # type: ignore[arg-type]


class TestCoalesceByFamily(unittest.TestCase):
    def test_splits_families(self) -> None:
        result = coalesce_by_family(
            ["2001:db8::/33", "10.0.0.0/25", "2001:db8:8000::/33", "10.0.0.128/25"]
        )
        self.assertEqual(result.ipv4, (ipaddress.IPv4Network("10.0.0.0/24"),))
        self.assertEqual(result.ipv6, (ipaddress.IPv6Network("2001:db8::/32"),))
        self.assertEqual(result.as_strings(), ["10.0.0.0/24", "2001:db8::/32"])

    def test_empty_families(self) -> None:
        result = coalesce_by_family(["192.0.2.0/24"])
        self.assertEqual(result.ipv6, ())
        self.assertEqual(coalesce_by_family([]), CoalescedPrefixes(ipv4=(), ipv6=()))

    def test_families_sorted(self) -> None:
        result = coalesce_by_family(["10.2.0.0/16", "10.0.0.0/16", "9.0.0.0/8"])
        self.assertEqual(
            [str(net) for net in result.ipv4],
            ["9.0.0.0/8", "10.0.0.0/16", "10.2.0.0/16"],
        )

    def test_result_is_frozen(self) -> None:
        result = coalesce_by_family(["10.0.0.0/8"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.ipv4 = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
