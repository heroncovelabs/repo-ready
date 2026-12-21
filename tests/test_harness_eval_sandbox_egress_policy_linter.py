import unittest

from repo_ready.harness_eval_sandbox_egress_policy_linter import RULES, EgressFinding, lintEgressAllowlist


def rules(entries: list) -> list[tuple[int, str, str]]:
    return [(f.index, f.entry, f.rule) for f in lintEgressAllowlist(entries)]


class TestCleanAllowlist(unittest.TestCase):
    def test_valid_hosts_and_wildcards_have_no_findings(self) -> None:
        entries = ["pypi.org", "*.pythonhosted.org", "registry.example.com", "Files.Example.NET."]
        self.assertEqual(lintEgressAllowlist(entries), [])

    def test_empty_allowlist_has_no_findings(self) -> None:
        self.assertEqual(lintEgressAllowlist([]), [])
        self.assertEqual(lintEgressAllowlist(()), [])


class TestWildcards(unittest.TestCase):
    def test_match_all_wildcards(self) -> None:
        self.assertEqual(
            rules(["*", "*.*", "*."]),
            [(0, "*", "wildcard_all"), (1, "*.*", "wildcard_all"), (2, "*.", "wildcard_all")],
        )

    def test_misplaced_wildcards(self) -> None:
        entries = ["api*.example.com", "api.*.example.com", "*api.example.com", "example.*", "**.example.com"]
        self.assertEqual([rule for _, _, rule in rules(entries)], ["wildcard_misplaced"] * len(entries))

    def test_top_level_domain_wildcard(self) -> None:
        self.assertEqual(rules(["*.com", "*.co.uk"]), [(0, "*.com", "wildcard_tld")])

    def test_wildcard_with_invalid_suffix(self) -> None:
        self.assertEqual(rules(["*.-bad.example.com"]), [(0, "*.-bad.example.com", "invalid_entry")])


class TestIpLiterals(unittest.TestCase):
    def test_public_ip_literals_are_warnings(self) -> None:
        entries = ["203.0.113.7", "198.51.100.0/24", "2001:db8::1", "[2001:db8::2]"]
        findings = lintEgressAllowlist(entries)
        self.assertEqual([(f.index, f.rule, f.severity) for f in findings], [(i, "ip_literal", "warning") for i in range(4)])

    def test_internal_ip_literals_are_errors(self) -> None:
        entries = [
            "10.1.2.3",
            "172.16.0.0/12",
            "192.168.1.1",
            "127.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "[fe80::1]",
            "fd00::1",
            "::ffff:10.0.0.1",
        ]
        findings = lintEgressAllowlist(entries)
        self.assertEqual([f.rule for f in findings], ["internal_ip"] * len(entries))
        self.assertTrue(all(f.severity == "error" for f in findings))

    def test_wide_range_spanning_internal_space_is_an_error(self) -> None:
        self.assertEqual(
            rules(["0.0.0.0/0", "64.0.0.0/2", "::/0"]),
            [(0, "0.0.0.0/0", "internal_ip"), (1, "64.0.0.0/2", "internal_ip"), (2, "::/0", "internal_ip")],
        )

    def test_malformed_ip_literals_are_invalid(self) -> None:
        entries = ["203.0.113.7/24", "203.0.113.7/33", "[203.0.113.7]:443", "2001:db8::zz"]
        self.assertEqual([rule for _, _, rule in rules(entries)], ["invalid_entry"] * len(entries))

    def test_numeric_hosts_that_resolve_as_ips_are_invalid(self) -> None:
        entries = ["2130706433", "0x7f000001", "127.1", "0x7f.1", "999.1.1.1"]
        self.assertEqual([rule for _, _, rule in rules(entries)], ["invalid_entry"] * len(entries))


class TestInvalidEntries(unittest.TestCase):
    def test_entries_that_are_not_bare_hosts(self) -> None:
        entries = [
            "",
            "   ",
            ".",
            "https://example.com",
            "example.com/path",
            "example.com:443",
            "user@example.com",
            "exa mple.com",
            "example..com",
            "-example.com",
            "example-.com",
            "exa_mple.com",
            "a" * 64 + ".com",
            ".".join(["abc"] * 64) + ".com",
        ]
        findings = lintEgressAllowlist(entries)
        self.assertEqual([(f.index, f.rule) for f in findings], [(i, "invalid_entry") for i in range(len(entries))])
        self.assertTrue(all(f.severity == "error" for f in findings))

    def test_longest_valid_label_is_accepted(self) -> None:
        self.assertEqual(lintEgressAllowlist(["a" * 63 + ".com"]), [])

    def test_rejects_non_sequence_input(self) -> None:
        for bad in ("example.com", b"example.com", None, 42, {"example.com"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lintEgressAllowlist(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_entries(self) -> None:
        with self.assertRaises(TypeError):
            lintEgressAllowlist(["example.com", 42])  # type: ignore[list-item]


class TestDuplicatesAndRedundancy(unittest.TestCase):
    def test_duplicates_are_detected_after_normalisation(self) -> None:
        entries = ["example.com", "EXAMPLE.com.", " example.com ", "203.0.113.7", "203.0.113.7/32"]
        self.assertEqual(
            rules(entries),
            [
                (1, "EXAMPLE.com.", "duplicate_entry"),
                (2, " example.com ", "duplicate_entry"),
                (3, "203.0.113.7", "ip_literal"),
                (4, "203.0.113.7/32", "ip_literal"),
                (4, "203.0.113.7/32", "duplicate_entry"),
            ],
        )

    def test_hosts_covered_by_wildcards_are_redundant(self) -> None:
        entries = ["api.example.com", "*.example.com", "*.cdn.example.com", "example.com", "notexample.com"]
        self.assertEqual(
            rules(entries),
            [(0, "api.example.com", "redundant_entry"), (2, "*.cdn.example.com", "redundant_entry")],
        )

    def test_duplicate_wildcard_is_reported_once(self) -> None:
        self.assertEqual(rules(["*.example.com", "*.example.com"]), [(1, "*.example.com", "duplicate_entry")])

    def test_invalid_entries_are_not_also_duplicates(self) -> None:
        self.assertEqual(rules(["*", "*"]), [(0, "*", "wildcard_all"), (1, "*", "wildcard_all")])


class TestOutput(unittest.TestCase):
    def test_finding_fields_and_message(self) -> None:
        (finding,) = lintEgressAllowlist(["169.254.169.254"])
        self.assertIsInstance(finding, EgressFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "index": 0,
                "entry": "169.254.169.254",
                "rule": "internal_ip",
                "severity": "error",
                "message": "entry '169.254.169.254' reaches internal or non-routable addresses",
            },
        )

    def test_findings_are_sorted_and_deterministic(self) -> None:
        entries = ["b.example.org", "*.example.org", "203.0.113.9", "*", "b.example.org"]
        first = lintEgressAllowlist(entries)
        self.assertEqual(first, lintEgressAllowlist(list(entries)))
        keys = [(f.index, RULES.index(f.rule)) for f in first]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [(f.index, f.rule) for f in first],
            [(0, "redundant_entry"), (2, "ip_literal"), (3, "wildcard_all"), (4, "duplicate_entry")],
        )

    def test_rules_are_unique(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))


if __name__ == "__main__":
    unittest.main()
