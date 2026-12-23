import unittest
from collections import Counter

from repo_ready.nginx_upstream_weight_picker_a23p1 import (
    MAX_WEIGHT,
    NoAvailableServerError,
    SmoothWeightedPicker,
    UpstreamConfigError,
    UpstreamServer,
    parse_server_list,
    pick_servers,
)

ABC = "server a weight=5; server b; server c;"


class TestParseServerList(unittest.TestCase):
    def test_upstream_block_with_comments_and_parameters(self) -> None:
        text = """
        # pool; with { punctuation }
        upstream backend {
            zone backend 64k;
            server app1.example.com:8080 weight=3 max_fails=2 fail_timeout=10s;
            server 10.0.0.2:80 down;  # drained
            server [::1]:9000 backup max_conns=10;
            server unix:/tmp/app#1.sock
                weight=2;
            keepalive 16;
        }
        """
        self.assertEqual(
            parse_server_list(text),
            (
                UpstreamServer("app1.example.com:8080", weight=3),
                UpstreamServer("10.0.0.2:80", down=True),
                UpstreamServer("[::1]:9000", backup=True),
                UpstreamServer("unix:/tmp/app#1.sock", weight=2),
            ),
        )

    def test_weight_bounds(self) -> None:
        servers = parse_server_list(f"server a weight=1; server b weight={MAX_WEIGHT};")
        self.assertEqual([s.weight for s in servers], [1, MAX_WEIGHT])

    def test_invalid_weights(self) -> None:
        for value in ("0", "-1", "+1", "1.5", "x", "", "\u0662", str(MAX_WEIGHT + 1), "9" * 5000):
            with self.subTest(value=value[:12]):
                with self.assertRaisesRegex(UpstreamConfigError, "line 1: weight"):
                    parse_server_list(f"server a weight={value};")

    def test_invalid_input(self) -> None:
        cases = {
            "": "no servers",
            "# only a comment": "no servers",
            "upstream u { }": "no servers",
            "server a": "missing ';'",
            "server;": "invalid server address",
            "server a:0;": "invalid server address",
            "server a:65536;": "invalid server address",
            "server unix:;": "invalid server address",
            "server http://a;": "invalid server address",
            "server a bogus;": "unsupported parameter",
            "server a weight;": "unsupported parameter",
            "server a down=1;": "unsupported parameter",
            "server a max_fails=;": "unsupported parameter",
            "server a weight=1 weight=2;": "duplicate parameter",
            "least_conn; server a;": "unsupported directive",
            "server a;;": "empty statement",
            "upstream u { server a;": "missing '}'",
            "server a; }": "unexpected '}'",
            "upstream u { server a }": "unexpected '}'",
            "http { server a; }": "unexpected '{'",
            "upstream u { server a; } server b;": "after upstream block",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(UpstreamConfigError, message):
                    parse_server_list(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(UpstreamConfigError, "line 2"):
            parse_server_list("server a;\nserver b nope;")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(UpstreamConfigError):
            parse_server_list(b"server a;")  # type: ignore[arg-type]

    def test_direct_construction_is_validated(self) -> None:
        for kwargs in ({"address": ""}, {"address": "a", "weight": 0}, {"address": "a", "weight": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(UpstreamConfigError):
                    UpstreamServer(**kwargs)


class TestSelection(unittest.TestCase):
    def test_smooth_sequence_repeats_each_cycle(self) -> None:
        cycle = ["a", "a", "b", "a", "c", "a", "a"]
        self.assertEqual(pick_servers(ABC, 14), cycle * 2)

    def test_cycle_counts_match_weights(self) -> None:
        picks = pick_servers("server a weight=7; server b weight=3; server c weight=2;", 12)
        self.assertEqual(Counter(picks), {"a": 7, "b": 3, "c": 2})

    def test_ties_follow_list_order(self) -> None:
        self.assertEqual(pick_servers("server b; server a;", 4), ["b", "a", "b", "a"])

    def test_down_flag_and_argument_excluded(self) -> None:
        text = "server a weight=9 down; server b weight=2; server c; server d;"
        self.assertEqual(pick_servers(text, 6, down=["d"]), ["b", "c", "b"] * 2)

    def test_down_argument_accepts_generator_and_marks_duplicates(self) -> None:
        text = "server a; server b; server a weight=5;"
        self.assertEqual(pick_servers(text, 2, down=(x for x in ["a"])), ["b", "b"])

    def test_backup_used_only_without_primaries(self) -> None:
        text = "server a; server b backup weight=2; server c backup; server d backup down;"
        self.assertEqual(pick_servers(text, 3), ["a", "a", "a"])
        self.assertEqual(pick_servers(text, 3, down={"a"}), ["b", "c", "b"])

    def test_all_down_raises(self) -> None:
        with self.assertRaises(NoAvailableServerError):
            pick_servers("server a down; server b backup;", 1, down=["b"])

    def test_zero_count(self) -> None:
        self.assertEqual(pick_servers(ABC, 0), [])
        self.assertEqual(pick_servers("server a down;", 0), [])

    def test_invalid_count(self) -> None:
        for count in (-1, 1.0, True, "1"):
            with self.subTest(count=count):
                with self.assertRaisesRegex(UpstreamConfigError, "count"):
                    pick_servers(ABC, count)  # type: ignore[arg-type]

    def test_invalid_down_argument(self) -> None:
        with self.assertRaisesRegex(UpstreamConfigError, "unknown down"):
            pick_servers(ABC, 1, down=["z"])
        with self.assertRaisesRegex(UpstreamConfigError, "not a string"):
            pick_servers(ABC, 1, down="a")

    def test_picker_keeps_state_independently(self) -> None:
        servers = parse_server_list(ABC)
        first, second = SmoothWeightedPicker(servers), SmoothWeightedPicker(servers)
        self.assertEqual([first.pick().address for _ in range(3)], ["a", "a", "b"])
        self.assertEqual(second.pick(), servers[0])
        self.assertEqual(first.pick().address, "a")

    def test_picker_rejects_empty_server_list(self) -> None:
        with self.assertRaises(UpstreamConfigError):
            SmoothWeightedPicker([])


if __name__ == "__main__":
    unittest.main()
