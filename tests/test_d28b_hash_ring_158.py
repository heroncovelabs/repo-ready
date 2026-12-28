import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_158 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    HashRing,
    HashRingError,
    Move,
    build_ring,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


def position(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


class TestBuildRing(unittest.TestCase):
    def test_points_per_node_and_sorted_order(self) -> None:
        ring = build_ring(["b", "a", "c"], vnodes=7)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.vnodes, 7)
        self.assertEqual(len(ring.points), 21)
        self.assertEqual(list(ring.points), sorted(ring.points))
        for node in ring.nodes:
            self.assertEqual(sum(1 for _, n in ring.points if n == node), 7)

    def test_point_positions_use_sha256_of_node_and_index(self) -> None:
        ring = build_ring(["only"], vnodes=3)
        expected = sorted((position(f"only#{i}"), "only") for i in range(3))
        self.assertEqual(ring.points, tuple(expected))

    def test_default_vnodes(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(len(ring.points), DEFAULT_VNODES)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["x", "y", "z"]), build_ring(("z", "x", "y")))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(build_ring(iter(["a", "b"]), 5), build_ring(["a", "b"], 5))

    def test_vnode_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], vnodes=1).points), 1)
        self.assertEqual(len(build_ring(["a"], vnodes=MAX_VNODES).points), MAX_VNODES)

    def test_empty_nodes_gives_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual((ring.nodes, ring.points), ((), ()))

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.vnodes = 2  # type: ignore[misc]


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["solo"], vnodes=4)
        self.assertEqual({ring.locate(k) for k in KEYS}, {"solo"})

    def test_key_goes_to_next_point_clockwise(self) -> None:
        key = "between"
        ring = HashRing(
            nodes=("a", "b"), vnodes=1, points=((position(key) - 1, "a"), (position(key) + 1, "b"))
        )
        self.assertEqual(ring.locate(key), "b")

    def test_wraps_past_top_of_ring(self) -> None:
        key = "wrap"
        below = position(key) - 1
        ring = HashRing(nodes=("first", "last"), vnodes=1, points=((0, "first"), (below, "last")))
        self.assertEqual(ring.locate(key), "first")

    def test_exact_point_match_belongs_to_that_point(self) -> None:
        key = "exact"
        ring = HashRing(
            nodes=("a", "b"), vnodes=1, points=((position(key), "a"), (position(key) + 1, "b"))
        )
        self.assertEqual(ring.locate(key), "a")

    def test_deterministic_and_spread_across_nodes(self) -> None:
        ring = build_ring(["n1", "n2", "n3", "n4"])
        first = [ring.locate(k) for k in KEYS]
        self.assertEqual(first, [build_ring(["n4", "n3", "n2", "n1"]).locate(k) for k in KEYS])
        counts = {node: first.count(node) for node in ring.nodes}
        self.assertTrue(all(count > 50 for count in counts.values()), counts)

    def test_empty_and_unicode_keys(self) -> None:
        ring = build_ring(["a", "b"])
        self.assertIn(ring.locate(""), ring.nodes)
        self.assertIn(ring.locate("ключ-✓"), ring.nodes)

    def test_empty_ring_raises(self) -> None:
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            build_ring([]).locate("k")

    def test_non_str_key_raises(self) -> None:
        ring = build_ring(["a"])
        for bad in (1, None, b"k"):
            with self.subTest(bad=bad), self.assertRaisesRegex(HashRingError, "key must be a str"):
                ring.locate(bad)  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_have_no_moves(self) -> None:
        ring = build_ring(["a", "b"])
        self.assertEqual(rebalance_diff(ring, ring, KEYS), ())

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        old = build_ring(["a", "b", "c"])
        new = build_ring(["a", "b", "c", "d"])
        moves = rebalance_diff(old, new, KEYS)
        self.assertTrue(moves)
        self.assertEqual({m.target for m in moves}, {"d"})
        for move in moves:
            self.assertEqual(move, Move(move.key, old.locate(move.key), "d"))
        self.assertLess(len(moves), len(KEYS) // 2)

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = build_ring(["a", "b", "c"])
        new = build_ring(["a", "c"])
        moves = rebalance_diff(old, new, KEYS)
        self.assertEqual({m.source for m in moves}, {"b"})
        self.assertEqual(len(moves), sum(1 for k in KEYS if old.locate(k) == "b"))

    def test_moves_sorted_by_key_and_deduplicated(self) -> None:
        old = build_ring(["a"], 10)
        new = build_ring(["b"], 10)
        moves = rebalance_diff(old, new, ["z", "m", "a", "m"])
        self.assertEqual(moves, (Move("a", "a", "b"), Move("m", "a", "b"), Move("z", "a", "b")))

    def test_empty_keys(self) -> None:
        self.assertEqual(rebalance_diff(build_ring([]), build_ring([]), []), ())

    def test_deterministic(self) -> None:
        old = build_ring(["a", "b"])
        new = build_ring(["a", "b", "c"])
        self.assertEqual(rebalance_diff(old, new, KEYS), rebalance_diff(old, new, reversed(KEYS)))

    def test_empty_ring_with_keys_raises(self) -> None:
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            rebalance_diff(build_ring([]), build_ring(["a"]), ["k"])

    def test_invalid_rings_raise(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "HashRing instances"):
            rebalance_diff(ring, ["a"], KEYS)  # type: ignore[arg-type]

    def test_invalid_keys_raise(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "not a single str"):
            rebalance_diff(ring, ring, "key")
        with self.assertRaisesRegex(HashRingError, "key must be a str"):
            rebalance_diff(ring, ring, ["ok", 3])  # type: ignore[list-item]


class TestBuildRingErrors(unittest.TestCase):
    def assert_error(self, message: str, *args: object) -> None:
        with self.assertRaisesRegex(HashRingError, message) as ctx:
            build_ring(*args)  # type: ignore[arg-type]
        self.assertIsInstance(ctx.exception, ValueError)

    def test_vnodes_type(self) -> None:
        for bad in (True, 1.5, "3", None):
            with self.subTest(bad=bad):
                self.assert_error("vnodes must be an int", ["a"], bad)

    def test_vnodes_range(self) -> None:
        for bad in (0, -1, MAX_VNODES + 1):
            with self.subTest(bad=bad):
                self.assert_error("vnodes must be between", ["a"], bad)

    def test_single_str_nodes(self) -> None:
        self.assert_error("not a single str", "abc")

    def test_non_str_node(self) -> None:
        self.assert_error("node name must be a str", ["a", 2])

    def test_blank_node(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                self.assert_error("must not be empty", ["a", bad])

    def test_duplicate_nodes(self) -> None:
        self.assert_error("unique", ["a", "b", "a"])


if __name__ == "__main__":
    unittest.main()
