import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_118 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    RING_SIZE,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    RingPoint,
    build_ring,
    hash_key,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashKey(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"alpha").digest()[:8], "big")
        self.assertEqual(hash_key("alpha"), expected)

    def test_range_and_empty_string(self) -> None:
        for value in ("", "a", "é中", "x" * 10_000):
            self.assertTrue(0 <= hash_key(value) < RING_SIZE)

    def test_rejects_non_str(self) -> None:
        for bad in (b"alpha", 1, None):
            with self.assertRaises(HashRingError):
                hash_key(bad)  # type: ignore[arg-type]


class TestBuildRing(unittest.TestCase):
    def test_point_count_and_sorted_order(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=10)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.vnodes, 10)
        self.assertEqual(len(ring.points), 30)
        positions = [point.position for point in ring.points]
        self.assertEqual(positions, sorted(positions))

    def test_point_positions_are_derived_from_node_and_replica(self) -> None:
        ring = build_ring(["a"], vnodes=3)
        self.assertEqual(
            sorted(ring.points, key=lambda point: point.replica),
            [RingPoint(hash_key(f"a#{i}"), "a", i) for i in range(3)],
        )

    def test_default_vnodes(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(len(ring.points), DEFAULT_VNODES)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["c", "a", "b"], 5), build_ring(("a", "b", "c"), 5))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(build_ring(iter(["b", "a"]), 2).nodes, ("a", "b"))

    def test_deterministic_across_builds(self) -> None:
        first = build_ring(["n1", "n2", "n3"], 50)
        second = build_ring(["n1", "n2", "n3"], 50)
        self.assertEqual(first, second)
        self.assertEqual(first.place(KEYS), second.place(KEYS))

    def test_empty_nodes_yield_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual((ring.nodes, ring.points), ((), ()))

    def test_vnode_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], 1).points), 1)
        self.assertEqual(len(build_ring(["a"], MAX_VNODES).points), MAX_VNODES)

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.vnodes = 2  # type: ignore[misc]

    def test_invalid_vnodes(self) -> None:
        for bad in (0, -1, MAX_VNODES + 1, True, 1.5, "10", None):
            with self.subTest(vnodes=bad), self.assertRaises(HashRingError):
                build_ring(["a"], bad)  # type: ignore[arg-type]

    def test_invalid_nodes(self) -> None:
        for bad in ("abc", b"abc", ["a", 1], ["a", None], ["a", ""], ["  "], ["a", "a"]):
            with self.subTest(nodes=bad), self.assertRaises(HashRingError):
                build_ring(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            build_ring(["a", "a"])
        self.assertEqual(str(ctx.exception), "duplicate node: 'a'")


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], 3)
        self.assertEqual(set(ring.place(KEYS).values()), {"only"})

    def test_locate_picks_first_point_clockwise(self) -> None:
        ring = build_ring(["a", "b", "c"], 4)
        for key in KEYS[:50]:
            position = hash_key(key)
            owner = next(
                (p.node for p in ring.points if p.position >= position), ring.points[0].node
            )
            self.assertEqual(ring.locate(key), owner)

    def test_wraps_around_past_last_point(self) -> None:
        position = hash_key("wrap")
        points = (RingPoint(position - 2, "low", 0), RingPoint(position - 1, "high", 0))
        ring = HashRing(("high", "low"), 1, points)
        self.assertEqual(ring.locate("wrap"), "low")

    def test_exact_position_belongs_to_that_point(self) -> None:
        position = hash_key("exact")
        ring = HashRing(("a", "b"), 1, (RingPoint(position, "a", 0), RingPoint(position + 1, "b", 0)))
        self.assertEqual(ring.locate("exact"), "a")

    def test_distribution_uses_all_nodes(self) -> None:
        ring = build_ring(["a", "b", "c", "d"], 100)
        counts = {node: 0 for node in ring.nodes}
        for node in ring.place(KEYS).values():
            counts[node] += 1
        for count in counts.values():
            self.assertGreater(count, len(KEYS) // 10)

    def test_place_sorts_and_dedupes_keys(self) -> None:
        ring = build_ring(["a", "b"], 10)
        placement = ring.place(["z", "a", "z", ""])
        self.assertEqual(list(placement), ["", "a", "z"])

    def test_place_empty_keys(self) -> None:
        self.assertEqual(build_ring([]).place([]), {})

    def test_empty_ring_cannot_locate(self) -> None:
        with self.assertRaises(HashRingError):
            build_ring([]).locate("k")

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(HashRingError):
            ring.locate(5)  # type: ignore[arg-type]
        for bad in ("abc", b"abc", ["ok", 3]):
            with self.subTest(keys=bad), self.assertRaises(HashRingError):
                ring.place(bad)  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b"], 20)
        self.assertEqual(rebalance_diff(ring, ring, KEYS), RebalanceDiff((), len(KEYS)))

    def test_adding_node_only_moves_keys_to_new_node(self) -> None:
        old = build_ring(["a", "b", "c"], 50)
        new = build_ring(["a", "b", "c", "d"], 50)
        diff = rebalance_diff(old, new, KEYS)
        self.assertGreater(diff.moved, 0)
        self.assertLess(diff.moved, len(KEYS) // 2)
        self.assertEqual(diff.moved + diff.unchanged, len(KEYS))
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertEqual([m.key for m in diff.moves], sorted(m.key for m in diff.moves))

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = build_ring(["a", "b", "c"], 50)
        new = build_ring(["a", "c"], 50)
        diff = rebalance_diff(old, new, KEYS)
        owned_by_b = sorted(k for k, node in old.place(KEYS).items() if node == "b")
        self.assertEqual([m.key for m in diff.moves], owned_by_b)
        self.assertTrue(all(m.source == "b" and m.target in {"a", "c"} for m in diff.moves))

    def test_move_records_owners(self) -> None:
        old = build_ring(["a"], 1)
        new = build_ring(["b"], 1)
        diff = rebalance_diff(old, new, ["k2", "k1", "k1"])
        self.assertEqual(diff.moves, (KeyMove("k1", "a", "b"), KeyMove("k2", "a", "b")))
        self.assertEqual(diff.unchanged, 0)

    def test_deterministic(self) -> None:
        old = build_ring(["a", "b"], 30)
        new = build_ring(["a", "b", "c"], 30)
        self.assertEqual(rebalance_diff(old, new, KEYS), rebalance_diff(old, new, reversed(KEYS)))

    def test_empty_keys(self) -> None:
        self.assertEqual(rebalance_diff(build_ring([]), build_ring([]), []), RebalanceDiff((), 0))

    def test_empty_ring_with_keys_raises(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(build_ring(["a"]), build_ring([]), ["k"])

    def test_invalid_arguments(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(HashRingError):
            rebalance_diff({}, ring, [])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, None, [])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "k")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
