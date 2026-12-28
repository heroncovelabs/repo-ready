import dataclasses
import unittest

from repo_ready.d28b_hash_ring_098 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    RING_SIZE,
    HashRing,
    HashRingError,
    Move,
    Placement,
    RebalanceDiff,
    RingPoint,
    assign,
    build_ring,
    hash_position,
    locate,
    rebalance,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashPosition(unittest.TestCase):
    def test_known_value(self) -> None:
        # First eight bytes of sha256(b"") interpreted big-endian.
        self.assertEqual(hash_position(""), 0xE3B0C44298FC1C14)

    def test_range_and_stability(self) -> None:
        for value in ("a", "b", "node#0", "ünïcode"):
            position = hash_position(value)
            self.assertTrue(0 <= position < RING_SIZE)
            self.assertEqual(position, hash_position(value))


class TestBuildRing(unittest.TestCase):
    def test_points_per_node_and_sorted(self) -> None:
        ring = build_ring(["b", "a", "c"], vnodes=10)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.vnodes, 10)
        self.assertEqual(len(ring.points), 30)
        positions = [p.position for p in ring.points]
        self.assertEqual(positions, sorted(positions))
        for node in ring.nodes:
            replicas = sorted(p.replica for p in ring.points if p.node == node)
            self.assertEqual(replicas, list(range(10)))

    def test_point_positions_use_node_and_replica(self) -> None:
        ring = build_ring(["solo"], vnodes=2)
        self.assertEqual(
            set(ring.points),
            {RingPoint(hash_position("solo#0"), "solo", 0), RingPoint(hash_position("solo#1"), "solo", 1)},
        )

    def test_default_vnodes(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(len(ring.points), DEFAULT_VNODES)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["x", "y", "z"], 8), build_ring(iter(["z", "x", "y"]), 8))

    def test_empty_nodes(self) -> None:
        self.assertEqual(build_ring([], vnodes=5), HashRing((), 5, ()))

    def test_vnode_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], vnodes=1).points), 1)
        self.assertEqual(len(build_ring(["a"], vnodes=MAX_VNODES).points), MAX_VNODES)

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.vnodes = 2  # type: ignore[misc]


class TestBuildRingErrors(unittest.TestCase):
    def assert_error(self, message: str, *args: object) -> None:
        with self.assertRaises(HashRingError) as ctx:
            build_ring(*args)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_vnodes_out_of_range(self) -> None:
        message = f"vnodes must be between 1 and {MAX_VNODES}"
        for vnodes in (0, -1, MAX_VNODES + 1):
            self.assert_error(message, ["a"], vnodes)

    def test_vnodes_wrong_type(self) -> None:
        for vnodes in (True, 1.0, "3", None):
            self.assert_error("vnodes must be an integer", ["a"], vnodes)

    def test_nodes_single_string(self) -> None:
        self.assert_error("nodes must be an iterable of strings, not a single value", "abc")
        self.assert_error("nodes must be an iterable of strings, not a single value", b"abc")

    def test_nodes_not_iterable(self) -> None:
        self.assert_error("nodes must be an iterable of strings", 42)
        self.assert_error("nodes must be an iterable of strings", None)

    def test_malformed_node_names(self) -> None:
        for bad in ("", "   ", 1, None, b"a"):
            self.assert_error("each node must be a non-empty string", ["a", bad])

    def test_duplicate_nodes(self) -> None:
        self.assert_error("nodes must not contain duplicates", ["a", "b", "a"])


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], vnodes=3)
        self.assertEqual({locate(ring, key) for key in KEYS}, {"only"})

    def test_key_maps_to_next_point_clockwise(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=4)
        for key in KEYS[:50]:
            position = hash_position(key)
            after = [p for p in ring.points if p.position >= position]
            expected = (after[0] if after else ring.points[0]).node
            self.assertEqual(locate(ring, key), expected)

    def test_wraps_past_highest_point(self) -> None:
        ring = build_ring(["a", "b"], vnodes=1)
        highest = ring.points[-1].position
        key = next(k for k in (f"w{i}" for i in range(100000)) if hash_position(k) > highest)
        self.assertEqual(locate(ring, key), ring.points[0].node)

    def test_key_on_point_belongs_to_that_point(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=4)
        self.assertEqual(locate(ring, "b#2"), "b")

    def test_empty_key_is_allowed(self) -> None:
        ring = build_ring(["a", "b"], vnodes=4)
        self.assertIn(locate(ring, ""), ring.nodes)

    def test_distribution_uses_every_node(self) -> None:
        ring = build_ring(["a", "b", "c", "d"], vnodes=64)
        counts = {node: 0 for node in ring.nodes}
        for key in KEYS:
            counts[locate(ring, key)] += 1
        self.assertTrue(all(count > 50 for count in counts.values()), counts)

    def test_empty_ring(self) -> None:
        with self.assertRaises(HashRingError) as ctx:
            locate(build_ring([]), "k")
        self.assertEqual(str(ctx.exception), "ring has no nodes")

    def test_non_string_key(self) -> None:
        ring = build_ring(["a"])
        for bad in (1, None, b"k"):
            with self.assertRaises(HashRingError) as ctx:
                locate(ring, bad)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), "each key must be a string")


class TestAssign(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=16)
        placements = assign(ring, ["k3", "k1", "k2", "k1"])
        self.assertEqual([p.key for p in placements], ["k1", "k2", "k3"])
        self.assertEqual(placements, tuple(Placement(p.key, locate(ring, p.key)) for p in placements))

    def test_deterministic(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=16)
        self.assertEqual(assign(ring, KEYS), assign(ring, reversed(KEYS)))

    def test_empty_keys(self) -> None:
        self.assertEqual(assign(build_ring(["a"]), []), ())
        self.assertEqual(assign(build_ring([]), []), ())

    def test_empty_ring_with_keys(self) -> None:
        with self.assertRaisesRegex(HashRingError, "^ring has no nodes$"):
            assign(build_ring([]), ["k"])

    def test_malformed_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "^keys must be an iterable of strings, not a single value$"):
            assign(ring, "abc")
        with self.assertRaisesRegex(HashRingError, "^keys must be an iterable of strings$"):
            assign(ring, 5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(HashRingError, "^each key must be a string$"):
            assign(ring, ["ok", 3])  # type: ignore[list-item]


class TestRebalance(unittest.TestCase):
    def test_identical_rings(self) -> None:
        ring = build_ring(["a", "b"], vnodes=8)
        diff = rebalance(ring, ring, KEYS)
        self.assertEqual(diff, RebalanceDiff((), len(KEYS)))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        old = build_ring(["a", "b", "c"], vnodes=32)
        new = build_ring(["a", "b", "c", "d"], vnodes=32)
        diff = rebalance(old, new, KEYS)
        self.assertTrue(diff.moves)
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertEqual(diff.total, len(KEYS))
        self.assertLess(diff.moved_fraction, 0.5)

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = build_ring(["a", "b", "c"], vnodes=32)
        new = build_ring(["a", "b"], vnodes=32)
        diff = rebalance(old, new, KEYS)
        owned_by_c = [p.key for p in assign(old, KEYS) if p.node == "c"]
        self.assertEqual([move.key for move in diff.moves], owned_by_c)
        self.assertTrue(all(move.source == "c" and move.target in ("a", "b") for move in diff.moves))

    def test_moves_match_assignments(self) -> None:
        old = build_ring(["a", "b"], vnodes=4)
        new = build_ring(["b", "c"], vnodes=4)
        before = {p.key: p.node for p in assign(old, KEYS)}
        after = {p.key: p.node for p in assign(new, KEYS)}
        expected = tuple(Move(k, before[k], after[k]) for k in sorted(before) if before[k] != after[k])
        diff = rebalance(old, new, reversed(KEYS))
        self.assertEqual(diff.moves, expected)
        self.assertEqual(diff.unchanged, len(KEYS) - len(expected))

    def test_duplicate_keys_counted_once(self) -> None:
        ring = build_ring(["a"], vnodes=1)
        self.assertEqual(rebalance(ring, ring, ["k", "k"]).total, 1)

    def test_empty_keys(self) -> None:
        diff = rebalance(build_ring([]), build_ring(["a"]), [])
        self.assertEqual(diff, RebalanceDiff((), 0))
        self.assertEqual(diff.total, 0)
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_empty_ring_with_keys(self) -> None:
        with self.assertRaisesRegex(HashRingError, "^ring has no nodes$"):
            rebalance(build_ring(["a"]), build_ring([]), ["k"])

    def test_malformed_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "^each key must be a string$"):
            rebalance(ring, ring, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
