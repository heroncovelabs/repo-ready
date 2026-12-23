import ipaddress
import unittest

from repo_ready.ip_cidr_allowlist_matcher_c23p1 import (
    AllowlistMatcher,
    parse_address,
    parse_network,
)


class TestParseAddress(unittest.TestCase):
    def test_parses_ipv4_and_ipv6(self) -> None:
        self.assertEqual(parse_address("10.1.2.3"), ipaddress.IPv4Address("10.1.2.3"))
        self.assertEqual(parse_address("2001:db8::1"), ipaddress.IPv6Address("2001:db8::1"))

    def test_rejects_empty_and_whitespace(self) -> None:
        for bad in ("", " 10.0.0.1", "10.0.0.1 ", "10.0.0. 1", "10.0.0.1\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_address(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 167772161, b"10.0.0.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_address(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_addresses(self) -> None:
        for bad in ("10.0.0.256", "1.2.3", "10.0.0.1.5", "gggg::1", "2001:db8::1::2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_address(bad)

    def test_rejects_zone_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_address("fe80::1%eth0")


class TestParseNetwork(unittest.TestCase):
    def test_parses_strict_networks(self) -> None:
        self.assertEqual(str(parse_network("10.0.0.0/8")), "10.0.0.0/8")
        self.assertEqual(str(parse_network("2001:db8::/32")), "2001:db8::/32")
        self.assertEqual(str(parse_network("203.0.113.7/32")), "203.0.113.7/32")

    def test_rejects_host_bits_set(self) -> None:
        for bad in ("10.0.0.1/8", "192.168.1.1/24", "2001:db8::1/32"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_network(bad)

    def test_requires_prefix_length(self) -> None:
        with self.assertRaises(ValueError):
            parse_network("10.0.0.0")

    def test_rejects_out_of_range_prefix(self) -> None:
        for bad in ("10.0.0.0/33", "2001:db8::/129", "10.0.0.0/-1", "10.0.0.0/x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_network(bad)

    def test_rejects_empty_whitespace_and_zone(self) -> None:
        for bad in ("", "10.0.0.0/8 ", "10.0.0.0/ 8", "fe80::/10%eth0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_network(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_network(None)  # type: ignore[arg-type]


class TestAllowlistMatcherConstruction(unittest.TestCase):
    def test_networks_are_deduplicated_and_sorted(self) -> None:
        matcher = AllowlistMatcher(["192.168.1.0/24", "10.0.0.0/8", "10.0.0.0/8", "2001:db8::/32"])
        self.assertEqual(
            matcher.networks,
            ("10.0.0.0/8", "192.168.1.0/24", "2001:db8::/32"),
        )

    def test_order_independent(self) -> None:
        first = AllowlistMatcher(["10.0.0.0/8", "172.16.0.0/12"])
        second = AllowlistMatcher(["172.16.0.0/12", "10.0.0.0/8"])
        self.assertEqual(first.networks, second.networks)

    def test_empty_allowlist_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AllowlistMatcher([])

    def test_bare_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AllowlistMatcher("10.0.0.0/8")  # type: ignore[arg-type]

    def test_malformed_entry_rejected(self) -> None:
        for bad in (["10.0.0.1/8"], ["10.0.0.0/8", ""], ["not-a-cidr/8"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                AllowlistMatcher(bad)


class TestAllowlistMatcherMatching(unittest.TestCase):
    def setUp(self) -> None:
        self.matcher = AllowlistMatcher(["10.0.0.0/8", "192.168.1.0/24", "2001:db8::/32"])

    def test_ipv4_inside_network(self) -> None:
        self.assertEqual(self.matcher.match("10.255.255.255"), "10.0.0.0/8")
        self.assertEqual(self.matcher.match("192.168.1.77"), "192.168.1.0/24")

    def test_ipv4_boundaries(self) -> None:
        self.assertEqual(self.matcher.match("10.0.0.0"), "10.0.0.0/8")
        self.assertIsNone(self.matcher.match("9.255.255.255"))
        self.assertIsNone(self.matcher.match("11.0.0.0"))
        self.assertIsNone(self.matcher.match("192.168.2.0"))

    def test_ipv6_inside_and_outside(self) -> None:
        self.assertEqual(self.matcher.match("2001:db8::1"), "2001:db8::/32")
        self.assertIsNone(self.matcher.match("2001:db9::1"))

    def test_allows_returns_bool(self) -> None:
        self.assertIs(self.matcher.allows("10.1.1.1"), True)
        self.assertIs(self.matcher.allows("8.8.8.8"), False)

    def test_ipv4_never_matches_ipv6_network(self) -> None:
        self.assertIsNone(self.matcher.match("2.0.0.0"))
        matcher = AllowlistMatcher(["::/0"])
        self.assertIsNone(AllowlistMatcher(["0.0.0.0/0"]).match("2001:db8::1"))
        self.assertTrue(matcher.allows("2001:db8::1"))
        self.assertFalse(matcher.allows("10.0.0.1"))

    def test_longest_prefix_wins(self) -> None:
        matcher = AllowlistMatcher(["10.0.0.0/8", "10.1.0.0/16", "10.1.2.0/24"])
        self.assertEqual(matcher.match("10.1.2.3"), "10.1.2.0/24")
        self.assertEqual(matcher.match("10.1.9.9"), "10.1.0.0/16")
        self.assertEqual(matcher.match("10.9.9.9"), "10.0.0.0/8")

    def test_single_host_and_catch_all(self) -> None:
        host = AllowlistMatcher(["203.0.113.7/32"])
        self.assertTrue(host.allows("203.0.113.7"))
        self.assertFalse(host.allows("203.0.113.8"))
        everything = AllowlistMatcher(["0.0.0.0/0"])
        self.assertEqual(everything.match("255.255.255.255"), "0.0.0.0/0")

    def test_malformed_address_raises(self) -> None:
        for bad in ("", "10.0.0.256", "10.0.0.1 ", "fe80::1%eth0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.matcher.match(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.matcher.allows(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
