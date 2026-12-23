import unittest
from dataclasses import FrozenInstanceError

from repo_ready.nginx_upstream_weight_picker_s23p1 import (
    UpstreamServer,
    parse_upstream_servers,
    smooth_weighted_sequence,
)

CONFIG = """\
# primary pool
server 10.0.0.1:8080 weight=5;
server 10.0.0.2:8080 down;   # maintenance window
server 10.0.0.3:8080 weight=2 down;

server 10.0.0.4:8080;
"""


class TestParseUpstreamServers(unittest.TestCase):
    def test_parses_weights_defaults_and_down_flags(self) -> None:
        servers = parse_upstream_servers(CONFIG)
        self.assertEqual(
            servers,
            [
                UpstreamServer("10.0.0.1:8080", 5, False),
                UpstreamServer("10.0.0.2:8080", 1, True),
                UpstreamServer("10.0.0.3:8080", 2, True),
                UpstreamServer("10.0.0.4:8080", 1, False),
            ],
        )

    def test_down_before_weight_is_accepted(self) -> None:
        (server,) = parse_upstream_servers("server a down weight=3;")
        self.assertEqual(server, UpstreamServer("a", 3, True))

    def test_empty_and_comment_only_input(self) -> None:
        self.assertEqual(parse_upstream_servers(""), [])
        self.assertEqual(parse_upstream_servers("\n  \n# only comments\n"), [])

    def test_missing_semicolon_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: directive must end"):
            parse_upstream_servers("server a;\nserver b")

    def test_non_server_directive_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected a 'server' directive"):
            parse_upstream_servers("upstream pool;")

    def test_missing_address_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "address is missing"):
            parse_upstream_servers("server ;")

    def test_invalid_weights_raise(self) -> None:
        for bad in ("weight=0", "weight=-1", "weight=", "weight=abc", "weight=1.5", "weight=+2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive integer"):
                parse_upstream_servers(f"server a {bad};")

    def test_duplicate_options_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate 'down'"):
            parse_upstream_servers("server a down down;")
        with self.assertRaisesRegex(ValueError, "duplicate 'weight'"):
            parse_upstream_servers("server a weight=1 weight=2;")

    def test_unknown_option_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown server option 'backup'"):
            parse_upstream_servers("server a backup;")

    def test_server_is_frozen(self) -> None:
        (server,) = parse_upstream_servers("server a;")
        with self.assertRaises(FrozenInstanceError):
            server.down = True  # type: ignore[misc]


class TestSmoothWeightedSequence(unittest.TestCase):
    def test_nginx_reference_sequence(self) -> None:
        servers = [
            UpstreamServer("a", 5),
            UpstreamServer("b", 1),
            UpstreamServer("c", 1),
        ]
        self.assertEqual(
            smooth_weighted_sequence(servers, 7),
            ["a", "a", "b", "a", "c", "a", "a"],
        )

    def test_two_servers_small_weights(self) -> None:
        servers = [UpstreamServer("a", 3), UpstreamServer("b", 1)]
        self.assertEqual(smooth_weighted_sequence(servers, 4), ["a", "a", "b", "a"])

    def test_cycle_repeats_exact_counts_per_total_weight(self) -> None:
        servers = [UpstreamServer("a", 5), UpstreamServer("b", 1), UpstreamServer("c", 1)]
        picks = smooth_weighted_sequence(servers, 14)
        self.assertEqual(picks[:7], picks[7:])
        self.assertEqual(picks.count("a"), 10)
        self.assertEqual(picks.count("b"), 2)
        self.assertEqual(picks.count("c"), 2)

    def test_equal_weights_round_robin_in_listed_order(self) -> None:
        servers = [UpstreamServer("x"), UpstreamServer("y"), UpstreamServer("z")]
        self.assertEqual(smooth_weighted_sequence(servers, 6), ["x", "y", "z", "x", "y", "z"])

    def test_default_weight_servers(self) -> None:
        servers = parse_upstream_servers("server p1;\nserver p2;")
        self.assertEqual(smooth_weighted_sequence(servers, 3), ["p1", "p2", "p1"])

    def test_down_servers_are_excluded(self) -> None:
        servers = [
            UpstreamServer("a", 5, down=True),
            UpstreamServer("b", 1),
            UpstreamServer("c", 1),
        ]
        self.assertEqual(smooth_weighted_sequence(servers, 4), ["b", "c", "b", "c"])

    def test_parsed_config_selection(self) -> None:
        servers = parse_upstream_servers(CONFIG)
        picks = smooth_weighted_sequence(servers, 6)
        self.assertNotIn("10.0.0.2:8080", picks)
        self.assertNotIn("10.0.0.3:8080", picks)
        self.assertEqual(picks.count("10.0.0.1:8080"), 5)
        self.assertEqual(picks.count("10.0.0.4:8080"), 1)

    def test_zero_count_returns_empty_even_without_servers(self) -> None:
        self.assertEqual(smooth_weighted_sequence([], 0), [])
        self.assertEqual(smooth_weighted_sequence([UpstreamServer("a", down=True)], 0), [])

    def test_is_deterministic(self) -> None:
        servers = [UpstreamServer("a", 2), UpstreamServer("b", 3)]
        self.assertEqual(
            smooth_weighted_sequence(servers, 10),
            smooth_weighted_sequence(list(servers), 10),
        )

    def test_accepts_generator_input(self) -> None:
        gen = (s for s in [UpstreamServer("a", 1), UpstreamServer("b", 1)])
        self.assertEqual(smooth_weighted_sequence(gen, 2), ["a", "b"])

    def test_no_available_servers_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no upstream servers"):
            smooth_weighted_sequence([], 1)
        with self.assertRaisesRegex(ValueError, "no upstream servers"):
            smooth_weighted_sequence([UpstreamServer("a", down=True)], 1)

    def test_invalid_count_raises(self) -> None:
        servers = [UpstreamServer("a")]
        for bad in (-1, 1.0, "2", None, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-negative integer"):
                smooth_weighted_sequence(servers, bad)  # type: ignore[arg-type]

    def test_invalid_weight_raises(self) -> None:
        for bad in (0, -2, 1.5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive integer"):
                smooth_weighted_sequence([UpstreamServer("a", bad)], 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
