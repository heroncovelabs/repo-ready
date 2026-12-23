import unittest
from collections import Counter

from repo_ready.nginx_upstream_weight_picker_c23p1 import (
    Server,
    UpstreamError,
    parse_server_list,
    pick_servers,
)


class TestParseServerList(unittest.TestCase):
    def test_bare_directives_keep_order_and_flags(self) -> None:
        text = """
            server a:80 weight=5;
            server b:80;
            server c:80 down weight=2;
            server unix:/tmp/d.sock backup;
        """
        self.assertEqual(
            parse_server_list(text),
            (
                Server("a:80", 5),
                Server("b:80"),
                Server("c:80", 2, down=True),
                Server("unix:/tmp/d.sock", backup=True),
            ),
        )

    def test_upstream_block_comments_and_ignored_settings(self) -> None:
        text = """# pool
            upstream app {
                zone app 64k;
                server [::1]:80 max_fails=3 fail_timeout=10s;# trailing
                # server commented:80;
                server b:80 max_conns=10 slow_start=30s resolve drain;
                keepalive 32;
            }
        """
        self.assertEqual(parse_server_list(text), (Server("[::1]:80"), Server("b:80")))

    def test_several_directives_on_one_line(self) -> None:
        self.assertEqual(
            parse_server_list("server a; server b;"), (Server("a"), Server("b"))
        )

    def test_invalid_input(self) -> None:
        cases = {
            "": "no servers",
            "# only a comment": "no servers",
            "upstream app { }": "no servers",
            "server a": "missing ';'",
            "server a\nserver b;": "invalid parameter",
            "server a;;": "empty directive",
            "server;": "missing an address",
            "server weight=2;": "missing an address",
            "server a weight=0;": "invalid weight",
            "server a weight=-1;": "invalid weight",
            "server a weight=1.5;": "invalid weight",
            "server a weight=;": "invalid weight",
            "server a weight=1234567890;": "invalid weight",
            "server a weight;": "invalid parameter",
            "server a down=1;": "invalid parameter",
            "server a max_fails=;": "invalid parameter",
            "server a bogus;": "invalid parameter",
            "server a weight=1 weight=2;": "duplicate parameter",
            "least_conn; server a;": "unsupported directive",
            "upstream app { server a;": "upstream block",
            "server a; }": "upstream block",
            "upstream a { server a; } upstream b { server b; }": "upstream block",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(UpstreamError, message):
                    parse_server_list(text)

    def test_non_string_input(self) -> None:
        with self.assertRaisesRegex(UpstreamError, "must be a string"):
            parse_server_list(b"server a;")  # type: ignore[arg-type]


class TestPickServers(unittest.TestCase):
    def setUp(self) -> None:
        self.servers = (Server("a", 5), Server("b"), Server("c"))

    def test_smooth_sequence_repeats_each_cycle(self) -> None:
        cycle = ["a", "a", "b", "a", "c", "a", "a"]
        self.assertEqual(pick_servers(self.servers, 14), cycle * 2)

    def test_counts_match_weights_over_a_cycle(self) -> None:
        servers = (Server("a", 3), Server("b", 7), Server("c", 2))
        self.assertEqual(
            Counter(pick_servers(servers, 120)), {"a": 30, "b": 70, "c": 20}
        )

    def test_ties_follow_listed_order(self) -> None:
        servers = (Server("z"), Server("y"), Server("x"))
        self.assertEqual(pick_servers(servers, 4), ["z", "y", "x", "z"])

    def test_duplicate_addresses_are_separate_entries(self) -> None:
        servers = (Server("a"), Server("a"), Server("b"))
        self.assertEqual(pick_servers(servers, 3), ["a", "a", "b"])
        self.assertEqual(pick_servers(servers, 2, down=["a"]), ["b", "b"])

    def test_marked_down_servers_are_excluded(self) -> None:
        servers = (Server("a", 5, down=True), Server("b", 2), Server("c"))
        self.assertEqual(pick_servers(servers, 3), ["b", "c", "b"])
        self.assertEqual(pick_servers(self.servers, 4, down={"a"}), ["b", "c"] * 2)

    def test_backup_used_only_without_available_primary(self) -> None:
        servers = (
            Server("a"),
            Server("b", 2, backup=True),
            Server("c", backup=True),
            Server("d", down=True, backup=True),
        )
        self.assertEqual(pick_servers(servers, 2), ["a", "a"])
        self.assertEqual(pick_servers(servers, 3, down=["a"]), ["b", "c", "b"])

    def test_zero_count(self) -> None:
        self.assertEqual(pick_servers(self.servers, 0), [])
        self.assertEqual(pick_servers((Server("a", down=True),), 0), [])

    def test_no_available_server(self) -> None:
        for servers in ((), (Server("a", down=True),)):
            with self.subTest(servers=servers):
                with self.assertRaisesRegex(UpstreamError, "no available server"):
                    pick_servers(servers, 1)

    def test_invalid_count(self) -> None:
        for count in (-1, 1.5, True, "2"):
            with self.subTest(count=count):
                with self.assertRaisesRegex(UpstreamError, "count"):
                    pick_servers(self.servers, count)  # type: ignore[arg-type]

    def test_invalid_down(self) -> None:
        with self.assertRaisesRegex(UpstreamError, "not a string"):
            pick_servers(self.servers, 1, down="a")
        with self.assertRaisesRegex(UpstreamError, "'x', 'y'"):
            pick_servers(self.servers, 1, down=["y", "x"])

    def test_invalid_server(self) -> None:
        for args in (("",), ("a", 0), ("a", True), ("a", 1.0)):
            with self.subTest(args=args):
                with self.assertRaises(UpstreamError):
                    Server(*args)


if __name__ == "__main__":
    unittest.main()
