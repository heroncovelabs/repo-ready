import tempfile
import unittest
from pathlib import Path

from repo_ready.hosts_file_entry_parser_a23p2 import parse_hosts, parse_hosts_file


class TestParsing(unittest.TestCase):
    def test_ipv4_and_ipv6_entries(self) -> None:
        result = parse_hosts("127.0.0.1 localhost\n::1\tip6-localhost  ip6-loopback\n")

        self.assertEqual(
            result,
            {
                "entries": [
                    {"line": 1, "address": "127.0.0.1", "version": 4, "hostnames": ["localhost"]},
                    {
                        "line": 2,
                        "address": "::1",
                        "version": 6,
                        "hostnames": ["ip6-localhost", "ip6-loopback"],
                    },
                ],
                "mapping": {"127.0.0.1": ["localhost"], "::1": ["ip6-localhost", "ip6-loopback"]},
                "issues": [],
                "ok": True,
            },
        )

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        text = "# header\n\n   \t\n  # 999.999.999.999 nope\n10.0.0.1 db # primary\n10.0.0.2 web#x y\n"

        result = parse_hosts(text)

        self.assertEqual(result["mapping"], {"10.0.0.1": ["db"], "10.0.0.2": ["web"]})
        self.assertEqual([entry["line"] for entry in result["entries"]], [5, 6])
        self.assertIs(result["ok"], True)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_hosts(""), {"entries": [], "mapping": {}, "issues": [], "ok": True})

    def test_repeated_addresses_are_merged_in_first_seen_order(self) -> None:
        result = parse_hosts("10.0.0.1 b a\n10.0.0.1 c B\n")

        self.assertEqual(result["mapping"], {"10.0.0.1": ["b", "a", "c"]})
        self.assertEqual(result["entries"][1]["hostnames"], ["c", "B"])

    def test_one_hostname_on_several_addresses(self) -> None:
        result = parse_hosts("127.0.0.1 localhost\n::1 localhost\n")

        self.assertEqual(result["mapping"], {"127.0.0.1": ["localhost"], "::1": ["localhost"]})

    def test_ipv6_spellings_share_a_canonical_key(self) -> None:
        result = parse_hosts("0:0:0:0:0:0:0:1 one\n::1 two\nFE80::ABCD three\n")

        self.assertEqual(result["mapping"], {"::1": ["one", "two"], "fe80::abcd": ["three"]})

    def test_ipv6_zone_and_mapped_ipv4(self) -> None:
        result = parse_hosts("fe80::1%lo0 localhost\n::ffff:10.0.0.1 mapped\n")

        self.assertIs(result["ok"], True)
        self.assertEqual([entry["version"] for entry in result["entries"]], [6, 6])
        self.assertIn("fe80::1%lo0", result["mapping"])

    def test_line_endings_and_byte_order_mark(self) -> None:
        result = parse_hosts("\ufeff10.0.0.1 a\r\n10.0.0.2 b\r10.0.0.3 c")

        self.assertEqual(
            [(entry["line"], entry["hostnames"]) for entry in result["entries"]],
            [(1, ["a"]), (2, ["b"]), (3, ["c"])],
        )
        self.assertIs(result["ok"], True)

    def test_unicode_line_separator_does_not_end_a_comment(self) -> None:
        result = parse_hosts("# note\u2028not-an-entry\n")

        self.assertEqual(result["issues"], [])


class TestIssues(unittest.TestCase):
    def test_invalid_addresses_are_flagged(self) -> None:
        invalid = (
            "256.0.0.1",
            "127.1",
            "1.2.3.4.5",
            "010.0.0.1",
            "10.0.0.0/8",
            "::1::",
            "gggg::1",
            "fe80::1%",
            "localhost",
        )
        for address in invalid:
            with self.subTest(address=address):
                result = parse_hosts(f"{address} host\n")

                self.assertEqual(
                    result["issues"],
                    [{"line": 1, "kind": "invalid_ip", "address": address, "hostnames": ["host"]}],
                )
                self.assertEqual(result["entries"], [])
                self.assertEqual(result["mapping"], {})
                self.assertIs(result["ok"], False)

    def test_address_without_hostname_is_flagged(self) -> None:
        result = parse_hosts("10.0.0.1 # no name\n")

        self.assertEqual(
            result["issues"],
            [{"line": 1, "kind": "missing_hostname", "address": "10.0.0.1", "hostnames": []}],
        )
        self.assertEqual(result["mapping"], {})

    def test_bad_lines_do_not_stop_parsing(self) -> None:
        result = parse_hosts("bad one\n10.0.0.1 good\n999.1.1.1\n")

        self.assertEqual(result["mapping"], {"10.0.0.1": ["good"]})
        self.assertEqual(
            [(issue["line"], issue["kind"]) for issue in result["issues"]],
            [(1, "invalid_ip"), (3, "invalid_ip")],
        )


class TestParseFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "hosts"

    def test_reads_str_and_path(self) -> None:
        self.path.write_bytes(b"\xef\xbb\xbf# caf\xff\r\n10.0.0.1 db\r\n")

        for path in (self.path, str(self.path)):
            result = parse_hosts_file(path)

            self.assertEqual(result["mapping"], {"10.0.0.1": ["db"]})
            self.assertIs(result["ok"], True)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            parse_hosts_file(self.path)


if __name__ == "__main__":
    unittest.main()
