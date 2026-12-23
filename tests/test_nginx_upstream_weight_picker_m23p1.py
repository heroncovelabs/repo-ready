import unittest
from collections import Counter

from repo_ready.nginx_upstream_weight_picker_m23p1 import (
    SmoothWeightedPicker,
    UpstreamServer,
    parse_upstream,
    smooth_weighted_sequence,
)


def server(address: str, weight: int = 1, down: bool = False) -> UpstreamServer:
    return UpstreamServer(address=address, weight=weight, down=down)


class TestUpstreamServer(unittest.TestCase):
    def test_defaults(self) -> None:
        s = UpstreamServer("10.0.0.1:80")
        self.assertEqual(s.weight, 1)
        self.assertFalse(s.down)

    def test_rejects_empty_or_malformed_address(self) -> None:
        for bad in ("", "10.0.0.1 80", "a;b", "a#b", "a{b}"):
            with self.subTest(address=bad), self.assertRaises(ValueError):
                UpstreamServer(bad)

    def test_rejects_non_string_address(self) -> None:
        with self.assertRaises(ValueError):
            UpstreamServer(None)  # type: ignore[arg-type]

    def test_rejects_non_positive_weight(self) -> None:
        for bad in (0, -3):
            with self.subTest(weight=bad), self.assertRaises(ValueError):
                UpstreamServer("a", weight=bad)

    def test_rejects_non_int_weight(self) -> None:
        with self.assertRaises(TypeError):
            UpstreamServer("a", weight=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            UpstreamServer("a", weight=True)  # type: ignore[arg-type]

    def test_rejects_non_bool_down(self) -> None:
        with self.assertRaises(TypeError):
            UpstreamServer("a", down=1)  # type: ignore[arg-type]


class TestParseUpstream(unittest.TestCase):
    def test_parses_weights_and_down_flags_in_order(self) -> None:
        text = """
        server 10.0.0.1:8080 weight=5;
        server 10.0.0.2:8080 weight=1 down;
        server 10.0.0.3:8080;
        """
        self.assertEqual(
            parse_upstream(text),
            [
                UpstreamServer("10.0.0.1:8080", 5, False),
                UpstreamServer("10.0.0.2:8080", 1, True),
                UpstreamServer("10.0.0.3:8080", 1, False),
            ],
        )

    def test_statements_may_share_a_line(self) -> None:
        servers = parse_upstream("server a weight=2; server b;")
        self.assertEqual([s.address for s in servers], ["a", "b"])
        self.assertEqual(servers[0].weight, 2)

    def test_comments_are_ignored(self) -> None:
        text = "# primary pool\nserver a weight=3; # hot\n# server b;\nserver c;\n"
        servers = parse_upstream(text)
        self.assertEqual([s.address for s in servers], ["a", "c"])

    def test_ignored_parameters_are_accepted(self) -> None:
        text = (
            "server a weight=2 max_fails=3 fail_timeout=30s max_conns=10 "
            "slow_start=10s backup resolve route=x service=y;"
        )
        servers = parse_upstream(text)
        self.assertEqual(servers, [UpstreamServer("a", 2, False)])

    def test_backup_does_not_change_weight_or_down(self) -> None:
        servers = parse_upstream("server a backup;")
        self.assertEqual(servers, [UpstreamServer("a", 1, False)])

    def test_blank_input_yields_no_servers(self) -> None:
        self.assertEqual(parse_upstream(""), [])
        self.assertEqual(parse_upstream("   \n  # only a comment\n"), [])
        self.assertEqual(parse_upstream(";;"), [])

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_upstream(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_upstream(b"server a;")  # type: ignore[arg-type]

    def test_rejects_non_server_directive(self) -> None:
        with self.assertRaises(ValueError):
            parse_upstream("listen 80;")

    def test_rejects_server_without_address(self) -> None:
        with self.assertRaises(ValueError):
            parse_upstream("server ;")

    def test_rejects_unknown_parameter(self) -> None:
        with self.assertRaises(ValueError):
            parse_upstream("server a colour=red;")
        with self.assertRaises(ValueError):
            parse_upstream("server a weights;")

    def test_rejects_bad_weights(self) -> None:
        for bad in ("weight=0", "weight=-1", "weight=abc", "weight=", "weight=1.5"):
            with self.subTest(param=bad), self.assertRaises(ValueError):
                parse_upstream(f"server a {bad};")

    def test_rejects_duplicate_weight_parameter(self) -> None:
        with self.assertRaises(ValueError):
            parse_upstream("server a weight=2 weight=3;")


class TestSmoothWeightedPicker(unittest.TestCase):
    def test_matches_nginx_reference_sequence(self) -> None:
        servers = [server("a", 5), server("b", 1), server("c", 1)]
        self.assertEqual(
            smooth_weighted_sequence(servers, 7),
            ["a", "a", "b", "a", "c", "a", "a"],
        )

    def test_is_deterministic_and_repeats_every_cycle(self) -> None:
        servers = [server("a", 5), server("b", 1), server("c", 1)]
        seq = smooth_weighted_sequence(servers, 21)
        self.assertEqual(seq[:7], seq[7:14])
        self.assertEqual(seq[:7], seq[14:])
        self.assertEqual(seq, smooth_weighted_sequence(servers, 21))

    def test_each_server_picked_in_proportion_to_weight(self) -> None:
        servers = [server("a", 3), server("b", 2), server("c", 1)]
        picker = SmoothWeightedPicker(servers)
        self.assertEqual(picker.cycle_length, 6)
        counts = Counter(picker.next_server() for _ in range(60))
        self.assertEqual(counts, Counter({"a": 30, "b": 20, "c": 10}))

    def test_picks_are_spread_out(self) -> None:
        servers = [server("a", 2), server("b", 1)]
        seq = smooth_weighted_sequence(servers, 6)
        self.assertEqual(seq, ["a", "b", "a", "a", "b", "a"])

    def test_equal_weights_round_robin_in_source_order(self) -> None:
        servers = [server("a"), server("b"), server("c")]
        self.assertEqual(
            smooth_weighted_sequence(servers, 6),
            ["a", "b", "c", "a", "b", "c"],
        )

    def test_single_server_always_selected(self) -> None:
        self.assertEqual(smooth_weighted_sequence([server("only", 7)], 4), ["only"] * 4)

    def test_down_servers_are_never_selected(self) -> None:
        servers = [server("a", 1), server("b", 100, down=True), server("c", 1)]
        seq = smooth_weighted_sequence(servers, 10)
        self.assertNotIn("b", seq)
        self.assertEqual(seq, ["a", "c"] * 5)

    def test_down_servers_do_not_count_toward_cycle_length(self) -> None:
        servers = [server("a", 2), server("b", 9, down=True)]
        picker = SmoothWeightedPicker(servers)
        self.assertEqual(picker.cycle_length, 2)
        self.assertEqual(picker.addresses, ("a",))

    def test_parsed_text_drives_selection(self) -> None:
        text = "server a weight=2; server b weight=1 down; server c weight=1;"
        servers = parse_upstream(text)
        self.assertEqual(smooth_weighted_sequence(servers, 6), ["a", "c", "a", "a", "c", "a"])

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(smooth_weighted_sequence([server("a")], 0), [])

    def test_addresses_are_in_source_order(self) -> None:
        servers = [server("z"), server("m", down=True), server("a")]
        self.assertEqual(SmoothWeightedPicker(servers).addresses, ("z", "a"))

    def test_rejects_when_no_live_servers(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedPicker([])
        with self.assertRaises(ValueError):
            SmoothWeightedPicker([server("a", down=True)])

    def test_rejects_duplicate_live_addresses(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedPicker([server("a"), server("a", 2)])

    def test_duplicate_addresses_allowed_when_one_is_down(self) -> None:
        picker = SmoothWeightedPicker([server("a"), server("a", 2, down=True)])
        self.assertEqual(picker.addresses, ("a",))

    def test_rejects_non_upstream_server_items(self) -> None:
        with self.assertRaises(TypeError):
            SmoothWeightedPicker(["a"])  # type: ignore[list-item]

    def test_sequence_rejects_bad_count(self) -> None:
        with self.assertRaises(ValueError):
            smooth_weighted_sequence([server("a")], -1)
        with self.assertRaises(TypeError):
            smooth_weighted_sequence([server("a")], 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            smooth_weighted_sequence([server("a")], True)  # type: ignore[arg-type]

    def test_sequence_rejects_no_live_servers(self) -> None:
        with self.assertRaises(ValueError):
            smooth_weighted_sequence([server("a", down=True)], 1)


if __name__ == "__main__":
    unittest.main()
