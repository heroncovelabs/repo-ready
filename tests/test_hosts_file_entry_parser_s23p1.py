import dataclasses
import textwrap
import unittest

from repo_ready.hosts_file_entry_parser_s23p1 import (
    REASON_INVALID_ADDRESS,
    REASON_NO_HOSTNAMES,
    HostEntry,
    HostsFileResult,
    InvalidHostsLine,
    parse_hosts,
)

SAMPLE = textwrap.dedent(
    """\
    # static lookup table
    127.0.0.1   localhost localhost.localdomain  # loopback
    ::1         localhost ip6-localhost

    10.0.0.5\tdb.internal   cache.internal
    999.1.1.1   bogus
    192.168.1.1
    """
)


class TestDataclasses(unittest.TestCase):
    def test_results_are_frozen(self) -> None:
        entry = HostEntry(1, "127.0.0.1", 4, ("localhost",))
        result = HostsFileResult(entries=(entry,), invalid=())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.address = "10.0.0.1"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.entries = ()  # type: ignore[misc]


class TestParseHosts(unittest.TestCase):
    def test_sample_entries_and_invalid_lines(self) -> None:
        result = parse_hosts(SAMPLE)
        self.assertEqual(
            result.entries,
            (
                HostEntry(2, "127.0.0.1", 4, ("localhost", "localhost.localdomain")),
                HostEntry(3, "::1", 6, ("localhost", "ip6-localhost")),
                HostEntry(5, "10.0.0.5", 4, ("db.internal", "cache.internal")),
            ),
        )
        self.assertEqual(
            result.invalid,
            (
                InvalidHostsLine(6, "999.1.1.1   bogus", REASON_INVALID_ADDRESS),
                InvalidHostsLine(7, "192.168.1.1", REASON_NO_HOSTNAMES),
            ),
        )

    def test_hostnames_flattened_in_file_order(self) -> None:
        result = parse_hosts(SAMPLE)
        self.assertEqual(
            result.hostnames,
            (
                "localhost",
                "localhost.localdomain",
                "localhost",
                "ip6-localhost",
                "db.internal",
                "cache.internal",
            ),
        )

    def test_ipv6_is_canonicalised(self) -> None:
        result = parse_hosts("2001:DB8::0001 host-a\n0:0:0:0:0:0:0:1 host-b\n")
        self.assertEqual(
            [(e.address, e.version) for e in result.entries],
            [("2001:db8::1", 6), ("::1", 6)],
        )

    def test_out_of_range_and_short_ipv4_are_rejected(self) -> None:
        result = parse_hosts("256.0.0.1 a\n1.2.3 b\n")
        self.assertEqual(result.entries, ())
        self.assertEqual(
            [line.line_number for line in result.invalid], [1, 2]
        )
        self.assertEqual(
            {line.reason for line in result.invalid}, {REASON_INVALID_ADDRESS}
        )

    def test_hostname_order_and_duplicates_are_kept(self) -> None:
        result = parse_hosts("10.1.1.1 b a b\n10.1.1.1 a\n")
        self.assertEqual(result.entries[0].hostnames, ("b", "a", "b"))
        self.assertEqual(result.entries[1].line_number, 2)
        self.assertEqual(len(result.hostnames), 4)

    def test_inline_and_full_line_comments_are_ignored(self) -> None:
        result = parse_hosts("# only a comment\n10.0.0.1 web # trailing words here\n")
        self.assertEqual(result.entries, (HostEntry(2, "10.0.0.1", 4, ("web",)),))
        self.assertEqual(result.invalid, ())

    def test_comment_only_line_with_invalid_address_is_not_flagged(self) -> None:
        result = parse_hosts("#999.9.9.9 gone\n")
        self.assertEqual(result, HostsFileResult(entries=(), invalid=()))

    def test_crlf_and_tab_separators(self) -> None:
        result = parse_hosts("10.0.0.2\tone\t two\r\n")
        self.assertEqual(result.entries[0].hostnames, ("one", "two"))
        self.assertEqual(result.entries[0].line_number, 1)

    def test_line_numbers_count_skipped_lines(self) -> None:
        result = parse_hosts("\n\n# note\n\n10.0.0.3 late\n")
        self.assertEqual(result.entries[0].line_number, 5)

    def test_invalid_text_keeps_comment_free_content(self) -> None:
        result = parse_hosts("not-an-ip host # note\n")
        self.assertEqual(
            result.invalid,
            (InvalidHostsLine(1, "not-an-ip host", REASON_INVALID_ADDRESS),),
        )

    def test_address_without_hostname_is_flagged(self) -> None:
        result = parse_hosts("fe80::1   # no names\n")
        self.assertEqual(
            result.invalid,
            (InvalidHostsLine(1, "fe80::1", REASON_NO_HOSTNAMES),),
        )

    def test_empty_and_whitespace_input(self) -> None:
        empty = HostsFileResult(entries=(), invalid=())
        for text in ("", "\n", "   \n\t\n", "# a\n# b"):
            self.assertEqual(parse_hosts(text), empty)
            self.assertEqual(parse_hosts(text).hostnames, ())

    def test_non_string_input_raises_type_error(self) -> None:
        for value in (b"127.0.0.1 localhost", None, 127):
            with self.assertRaises(TypeError):
                parse_hosts(value)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_hosts(SAMPLE), parse_hosts(SAMPLE))


if __name__ == "__main__":
    unittest.main()
