import dataclasses
import unittest

from repo_ready.d28b_hash_ring_018 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    Move,
    RebalanceDiff,
    VirtualNode,
    build_ring,
    hash_key,
    place_keys,
    rebalance_diff,
)

KEYS = [f"user:{i}" for i in range(500)]


class TestHashKey(unittest.TestCase):
    def test_known_value(self) -> None:
        # First eight bytes of SHA-256("") = e3b0c44298fc1c14...
        self.assertEqual(hash_key(""), 0xE3B0C44298FC1C14)

    def test_range_and_stability(self) -> None:
        for key in KEYS[:50]:
            value = hash_key(key)
            self.assertTrue(0 <= value < RING_SIZE)
            self.assertEqual(value, hash_key(key))

    def test_unicode(self) -> None:
        self.assertNotEqual(hash_key("café"), hash_key("cafe"))


class TestBuildRing(unittest.TestCase):
    def test_structure(self) -> None:
        ring = build_ring(["b", "a", "c"], replicas=3)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.replicas, 3)
        self.assertEqual(len(ring.points), 9)
        self.assertEqual(
            sorted((p.node, p.replica) for p in ring.points),
            [(n, r) for n in "abc" for r in range(3)],
        )
        positions = [p.position for p in ring.points]
        self.assertEqual(positions, sorted(positions))

    def test_point_positions(self) -> None:
        ring = build_ring(["only"], replicas=2)
        self.assertEqual(
            set(ring.points),
            {VirtualNode(hash_key("only#0"), "only", 0), VirtualNode(hash_key("only#1"), "only", 1)},
        )

    def test_default_replicas(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring.points), DEFAULT_REPLICAS)

    def test_replica_bounds(self) -> None:
        self.assertEqual(len(build_ring(["a"], replicas=1).points), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).points), MAX_REPLICAS)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["x", "y", "z"]), build_ring(("z", "x", "y")))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(build_ring(iter(["a", "b"])), build_ring(["a", "b"]))

    def test_frozen(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.replicas = 2  # type: ignore[misc]


class TestBuildRingErrors(unittest.TestCase):
    def assert_error(self, message: str, *args: object, **kwargs: object) -> None:
        with self.assertRaises(HashRingError) as ctx:
            build_ring(*args, **kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_empty_nodes(self) -> None:
        self.assert_error("nodes must not be empty", [])

    def test_string_nodes(self) -> None:
        self.assert_error("nodes must be a collection of strings, not a string", "abc")

    def test_non_string_node(self) -> None:
        self.assert_error("node must be a string", ["a", 1])
        self.assert_error("node must be a string", [None])

    def test_empty_node_name(self) -> None:
        self.assert_error("node must not be empty", ["a", ""])

    def test_duplicate_nodes(self) -> None:
        self.assert_error("nodes must be unique", ["a", "b", "a"])

    def test_replicas_type(self) -> None:
        for bad in (True, 2.0, "3", None):
            with self.subTest(replicas=bad):
                self.assert_error("replicas must be an int", ["a"], replicas=bad)

    def test_replicas_range(self) -> None:
        message = f"replicas must be between 1 and {MAX_REPLICAS}"
        for bad in (0, -1, MAX_REPLICAS + 1):
            with self.subTest(replicas=bad):
                self.assert_error(message, ["a"], replicas=bad)


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["solo"], replicas=4)
        self.assertEqual({ring.locate(key) for key in KEYS}, {"solo"})

    def test_matches_clockwise_rule(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=5)
        for key in KEYS[:100]:
            position = hash_key(key)
            after = [p for p in ring.points if p.position >= position]
            expected = (after or list(ring.points))[0].node
            self.assertEqual(ring.locate(key), expected)

    def test_wraparound_past_last_point(self) -> None:
        first = VirtualNode(10, "low", 0)
        last = VirtualNode(RING_SIZE - 10, "high", 0)
        ring = HashRing(("high", "low"), 1, (first, last))
        for key in KEYS:
            position = hash_key(key)
            expected = "low" if position <= 10 or position > RING_SIZE - 10 else "high"
            self.assertEqual(ring.locate(key), expected)

    def test_key_past_last_point_wraps_to_first(self) -> None:
        position = hash_key("probe")
        ring = HashRing(
            ("a", "b"),
            1,
            (VirtualNode(position - 2, "a", 0), VirtualNode(position - 1, "b", 0)),
        )
        self.assertEqual(ring.locate("probe"), "a")

    def test_exact_point_position_is_owned_by_that_point(self) -> None:
        position = hash_key("probe")
        ring = HashRing(
            ("a", "b"),
            1,
            (VirtualNode(position - 1, "a", 0), VirtualNode(position, "b", 0)),
        )
        self.assertEqual(ring.locate("probe"), "b")

    def test_collision_tie_break_is_deterministic(self) -> None:
        position = hash_key("probe")
        ring = HashRing(
            ("a", "b"),
            1,
            (VirtualNode(position, "a", 0), VirtualNode(position, "b", 0)),
        )
        self.assertEqual(ring.locate("probe"), "a")

    def test_distribution_is_reasonable(self) -> None:
        ring = build_ring(["a", "b", "c", "d"], replicas=128)
        counts: dict[str, int] = {}
        for key in KEYS:
            owner = ring.locate(key)
            counts[owner] = counts.get(owner, 0) + 1
        self.assertEqual(set(counts), {"a", "b", "c", "d"})
        for count in counts.values():
            self.assertGreater(count, len(KEYS) // 8)

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "^key must not be empty$"):
            ring.locate("")
        with self.assertRaisesRegex(HashRingError, "^key must be a string$"):
            ring.locate(42)  # type: ignore[arg-type]


class TestPlaceKeys(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        ring = build_ring(["a", "b"])
        placement = place_keys(ring, ["k3", "k1", "k2", "k1"])
        self.assertEqual(list(placement), ["k1", "k2", "k3"])
        self.assertEqual(placement, {key: ring.locate(key) for key in ("k1", "k2", "k3")})

    def test_empty_keys(self) -> None:
        self.assertEqual(place_keys(build_ring(["a"]), []), {})

    def test_deterministic_across_builds(self) -> None:
        first = place_keys(build_ring(["n1", "n2", "n3"]), KEYS)
        second = place_keys(build_ring(["n3", "n1", "n2"]), reversed(KEYS))
        self.assertEqual(first, second)

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "not a string$"):
            place_keys(ring, "abc")
        with self.assertRaisesRegex(HashRingError, "^key must be a string$"):
            place_keys(ring, ["a", 1])  # type: ignore[list-item]
        with self.assertRaisesRegex(HashRingError, "^key must be a string$"):
            place_keys(ring, [["unhashable"]])  # type: ignore[list-item]
        with self.assertRaisesRegex(HashRingError, "^key must not be empty$"):
            place_keys(ring, ["ok", ""])


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings(self) -> None:
        ring = build_ring(["a", "b"])
        diff = rebalance_diff(ring, ring, KEYS)
        self.assertEqual(diff, RebalanceDiff((), len(KEYS)))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(build_ring(["a"]), build_ring(["b"]), [])
        self.assertEqual(diff, RebalanceDiff((), 0))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertTrue(diff.moves)
        self.assertEqual({move.target for move in diff.moves}, {"d"})
        self.assertLess(diff.moved_fraction, 0.5)
        moved = {move.key for move in diff.moves}
        placement = place_keys(after, KEYS)
        self.assertEqual(moved, {key for key, node in placement.items() if node == "d"})

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "c"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertEqual({move.source for move in diff.moves}, {"b"})
        owned_by_b = {key for key, node in place_keys(before, KEYS).items() if node == "b"}
        self.assertEqual({move.key for move in diff.moves}, owned_by_b)

    def test_complete_replacement(self) -> None:
        diff = rebalance_diff(build_ring(["old"]), build_ring(["new"]), ["k2", "k1", "k2"])
        self.assertEqual(diff.moves, (Move("k1", "old", "new"), Move("k2", "old", "new")))
        self.assertEqual(diff.total_keys, 2)
        self.assertEqual(diff.moved_fraction, 1.0)

    def test_moves_sorted_and_deterministic(self) -> None:
        before, after = build_ring(["a", "b"]), build_ring(["a", "b", "c"])
        first = rebalance_diff(before, after, KEYS)
        self.assertEqual(first, rebalance_diff(before, after, reversed(KEYS)))
        keys = [move.key for move in first.moves]
        self.assertEqual(keys, sorted(keys))

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "abc")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
