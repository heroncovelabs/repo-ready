import unittest
from dataclasses import FrozenInstanceError

from repo_ready.nginx_upstream_weight_picker_a23p2 import (
    UpstreamServer,
    parse_server_list,
    smooth_weighted_selections,
)


class TestParseServerList(unittest.TestCase):
    def test_parses_weights_defaults_and_down_flag(self) -> None:
        text = "10.0.0.1:8080 weight=5\n10.0.0.2:8080\n10.0.0.3:8080 weight=2 down\n"
        self.assertEqual(
            parse_server_list(text),
            [
                UpstreamServer("10.0.0.1:8080", 5, False),
                UpstreamServer("10.0.0.2:8080", 1, False),
                UpstreamServer("10.0.0.3:8080", 2, True),
            ],
        )

    def test_down_flag_before_weight_and_whitespace(self) -> None:
        (server,) = parse_server_list("   app:80   down   weight=3   ")
        self.assertEqual(server, UpstreamServer("app:80", 3, True))

    def test_blank_lines_and_comments_ignored(self) -> None:
        text = "# upstream pool\n\n a:1 weight=2  # primary\n   \n# b:1\nb:1\n"
        self.assertEqual(
            parse_server_list(text),
            [UpstreamServer("a:1", 2, False), UpstreamServer("b:1", 1, False)],
        )

    def test_empty_text_gives_empty_list(self) -> None:
        self.assertEqual(parse_server_list(""), [])
        self.assertEqual(parse_server_list("\n# only comments\n"), [])

    def test_preserves_input_order(self) -> None:
        servers = parse_server_list("c:1\na:1\nb:1\n")
        self.assertEqual([s.address for s in servers], ["c:1", "a:1", "b:1"])

    def test_weight_boundaries(self) -> None:
        self.assertEqual(parse_server_list("a:1 weight=1")[0].weight, 1)
        self.assertEqual(parse_server_list("a:1 weight=0010")[0].weight, 10)

    def test_invalid_weights_raise(self) -> None:
        for line in ("a:1 weight=0", "a:1 weight=-2", "a:1 weight=x", "a:1 weight=", "a:1 weight=1.5"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_server_list(line)

    def test_unknown_option_and_duplicates_raise(self) -> None:
        for text in (
            "a:1 backup",
            "a:1 weight=2 weight=3",
            "a:1 down down",
            "a:1\na:1 weight=2",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_server_list(text)

    def test_error_message_names_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_server_list("a:1\nb:1 weight=0\n")

    def test_non_string_input_raises(self) -> None:
        for bad in (None, 3, ["a:1"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_server_list(bad)  # type: ignore[arg-type]

    def test_server_is_frozen(self) -> None:
        server = UpstreamServer("a:1")
        with self.assertRaises(FrozenInstanceError):
            server.weight = 4  # type: ignore[misc]


class TestSmoothWeightedSelections(unittest.TestCase):
    def test_matches_nginx_smooth_sequence(self) -> None:
        servers = [
            UpstreamServer("a", 5),
            UpstreamServer("b", 1),
            UpstreamServer("c", 1),
        ]
        self.assertEqual(
            smooth_weighted_selections(servers, 7),
            ["a", "a", "b", "a", "c", "a", "a"],
        )

    def test_cycle_repeats_exactly(self) -> None:
        servers = [UpstreamServer("a", 5), UpstreamServer("b", 1), UpstreamServer("c", 1)]
        picks = smooth_weighted_selections(servers, 14)
        self.assertEqual(picks[:7], picks[7:])
        self.assertEqual({p: picks.count(p) for p in "abc"}, {"a": 10, "b": 2, "c": 2})

    def test_equal_weights_round_robin_in_input_order(self) -> None:
        servers = [UpstreamServer("x"), UpstreamServer("y"), UpstreamServer("z")]
        self.assertEqual(smooth_weighted_selections(servers, 6), ["x", "y", "z", "x", "y", "z"])

    def test_single_server(self) -> None:
        self.assertEqual(smooth_weighted_selections([UpstreamServer("only", 9)], 3), ["only"] * 3)

    def test_down_servers_are_excluded(self) -> None:
        servers = [
            UpstreamServer("a", 5),
            UpstreamServer("b", 1, down=True),
            UpstreamServer("c", 1),
        ]
        picks = smooth_weighted_selections(servers, 6)
        self.assertNotIn("b", picks)
        self.assertEqual(picks, ["a", "a", "a", "c", "a", "a"])

    def test_down_server_does_not_change_active_weights(self) -> None:
        active = [UpstreamServer("a", 2), UpstreamServer("c", 1)]
        with_down = active + [UpstreamServer("b", 100, down=True)]
        self.assertEqual(
            smooth_weighted_selections(with_down, 6),
            smooth_weighted_selections(active, 6),
        )

    def test_count_zero_returns_empty(self) -> None:
        self.assertEqual(smooth_weighted_selections([UpstreamServer("a")], 0), [])

    def test_count_zero_with_no_available_servers_returns_empty(self) -> None:
        self.assertEqual(smooth_weighted_selections([], 0), [])

    def test_no_available_servers_raises(self) -> None:
        with self.assertRaises(ValueError):
            smooth_weighted_selections([], 1)
        with self.assertRaises(ValueError):
            smooth_weighted_selections([UpstreamServer("a", down=True)], 2)

    def test_invalid_count_raises(self) -> None:
        servers = [UpstreamServer("a")]
        for bad in (-1, 1.0, "2", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                smooth_weighted_selections(servers, bad)  # type: ignore[arg-type]

    def test_invalid_server_entries_raise(self) -> None:
        with self.assertRaises(ValueError):
            smooth_weighted_selections([("a", 1)], 1)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            smooth_weighted_selections([UpstreamServer("", 1)], 1)
        with self.assertRaises(ValueError):
            smooth_weighted_selections([UpstreamServer("a b", 1)], 1)
        with self.assertRaises(ValueError):
            smooth_weighted_selections([UpstreamServer("a", 0)], 1)
        with self.assertRaises(ValueError):
            smooth_weighted_selections([UpstreamServer("a", True)], 1)  # type: ignore[arg-type]

    def test_parse_then_select_end_to_end(self) -> None:
        text = "a:80 weight=3\nb:80 weight=1 down\nc:80 weight=1\n"
        picks = smooth_weighted_selections(parse_server_list(text), 4)
        self.assertEqual(picks, ["a:80", "a:80", "c:80", "a:80"])

    def test_deterministic_across_calls(self) -> None:
        servers = parse_server_list("a:1 weight=4\nb:1 weight=2\nc:1 weight=1\n")
        self.assertEqual(
            smooth_weighted_selections(servers, 20),
            smooth_weighted_selections(servers, 20),
        )


if __name__ == "__main__":
    unittest.main()
