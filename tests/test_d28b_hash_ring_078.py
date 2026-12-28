import dataclasses
import hashlib
import unittest
from collections import Counter

from repo_ready.d28b_hash_ring_078 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    VirtualNode,
    assign,
    build_ring,
    hash_position,
    locate,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(2000)]


class TestHashPosition(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"node-a#0").digest()[:8], "big")
        self.assertEqual(hash_position("node-a#0"), expected)

    def test_within_ring_bounds(self) -> None:
        for value in ("", "a", "é", "x" * 1000):
            self.assertTrue(0 <= hash_position(value) < RING_SIZE)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(HashRingError):
            hash_position(b"bytes")  # type: ignore[arg-type]


class TestBuildRing(unittest.TestCase):
    def test_structure(self) -> None:
        ring = build_ring(["b", "a"], replicas=3)
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(ring.replicas, 3)
        self.assertEqual(len(ring.points), 6)
        positions = [p.position for p in ring.points]
        self.assertEqual(positions, sorted(positions))
        self.assertIn(VirtualNode(hash_position("a#2"), "a", 2), ring.points)

    def test_default_replicas(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring.points), DEFAULT_REPLICAS)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["a", "b", "c"], 8), build_ring(("c", "a", "b"), 8))

    def test_accepts_generator(self) -> None:
        ring = build_ring((name for name in ["x", "y"]), 2)
        self.assertEqual(ring.nodes, ("x", "y"))

    def test_empty_nodes_gives_empty_ring(self) -> None:
        ring = build_ring([], 5)
        self.assertEqual(ring, HashRing((), 5, ()))

    def test_replica_bounds(self) -> None:
        self.assertEqual(len(build_ring(["a"], 1).points), 1)
        self.assertEqual(len(build_ring(["a"], MAX_REPLICAS).points), MAX_REPLICAS)

    def test_is_frozen(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.replicas = 2  # type: ignore[misc]

    def test_invalid_replicas(self) -> None:
        for bad in (0, -1, MAX_REPLICAS + 1, True, 2.0, "3", None):
            with self.subTest(replicas=bad), self.assertRaises(HashRingError):
                build_ring(["a"], bad)  # type: ignore[arg-type]

    def test_invalid_nodes(self) -> None:
        for bad in ("abc", b"abc", None, 5, ["a", ""], ["a", "  "], ["a", 1], ["a", "a"]):
            with self.subTest(nodes=bad), self.assertRaises(HashRingError):
                build_ring(bad, 2)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            build_ring(["dup", "dup"])
        self.assertEqual(str(ctx.exception), "duplicate node name 'dup'")


class TestLocateAndAssign(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = build_ring(["alpha", "beta", "gamma"], 32)

    def test_locate_returns_known_node(self) -> None:
        self.assertIn(locate(self.ring, "user:42"), self.ring.nodes)

    def test_locate_is_deterministic(self) -> None:
        rebuilt = build_ring(["gamma", "beta", "alpha"], 32)
        for key in KEYS[:200]:
            self.assertEqual(locate(self.ring, key), locate(rebuilt, key))

    def test_locate_follows_clockwise_successor(self) -> None:
        ring = build_ring(["a", "b"], 4)
        first, last = ring.points[0], ring.points[-1]
        for key in KEYS[:200]:
            position = hash_position(key)
            successor = next((p for p in ring.points if p.position >= position), first)
            self.assertEqual(locate(ring, key), successor.node)
            if position > last.position:
                self.assertEqual(locate(ring, key), first.node)

    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["solo"], 1)
        self.assertEqual(set(assign(ring, KEYS[:50]).values()), {"solo"})

    def test_assign_sorted_and_deduplicated(self) -> None:
        result = assign(self.ring, ["k3", "k1", "k2", "k1"])
        self.assertEqual(list(result), ["k1", "k2", "k3"])
        self.assertEqual(result, {k: locate(self.ring, k) for k in ("k1", "k2", "k3")})

    def test_assign_empty_keys(self) -> None:
        self.assertEqual(assign(self.ring, []), {})
        self.assertEqual(assign(build_ring([]), []), {})

    def test_distribution_uses_all_nodes(self) -> None:
        counts = Counter(assign(self.ring, KEYS).values())
        self.assertEqual(set(counts), set(self.ring.nodes))
        for node in self.ring.nodes:
            self.assertGreater(counts[node], len(KEYS) // 10)

    def test_empty_ring_cannot_place_keys(self) -> None:
        with self.assertRaisesRegex(HashRingError, "ring has no nodes"):
            locate(build_ring([]), "k")
        with self.assertRaisesRegex(HashRingError, "ring has no nodes"):
            assign(build_ring([]), ["k"])

    def test_invalid_keys(self) -> None:
        for bad in ("", 1, None, b"k"):
            with self.subTest(key=bad), self.assertRaises(HashRingError):
                locate(self.ring, bad)  # type: ignore[arg-type]
        for bad_keys in ("abc", None, ["ok", 3], ["ok", ""]):
            with self.subTest(keys=bad_keys), self.assertRaises(HashRingError):
                assign(self.ring, bad_keys)  # type: ignore[arg-type]

    def test_invalid_ring(self) -> None:
        with self.assertRaises(HashRingError):
            locate({"nodes": ["a"]}, "k")  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b"], 16)
        diff = rebalance_diff(ring, ring, KEYS[:100])
        self.assertEqual(diff, RebalanceDiff((), 100))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"], 64)
        after = build_ring(["a", "b", "c", "d"], 64)
        diff = rebalance_diff(before, after, KEYS)
        self.assertTrue(diff.moves)
        self.assertEqual({move.target for move in diff.moves}, {"d"})
        self.assertLess(diff.moved_fraction, 0.5)
        old = assign(before, KEYS)
        for move in diff.moves:
            self.assertEqual(move.source, old[move.key])

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"], 64)
        after = build_ring(["a", "c"], 64)
        diff = rebalance_diff(before, after, KEYS)
        owned_by_b = [k for k, node in assign(before, KEYS).items() if node == "b"]
        self.assertEqual([move.key for move in diff.moves], sorted(owned_by_b))
        self.assertEqual({move.source for move in diff.moves}, {"b"})

    def test_moves_sorted_and_deterministic(self) -> None:
        before = build_ring(["a", "b"], 8)
        after = build_ring(["a", "b", "c"], 8)
        keys = list(reversed(KEYS[:300]))
        diff = rebalance_diff(before, after, keys)
        self.assertEqual([m.key for m in diff.moves], sorted(m.key for m in diff.moves))
        self.assertEqual(diff, rebalance_diff(before, after, sorted(keys)))
        self.assertIsInstance(diff.moves[0], KeyMove)

    def test_duplicate_keys_counted_once(self) -> None:
        ring = build_ring(["a"], 1)
        self.assertEqual(rebalance_diff(ring, ring, ["k", "k"]).total_keys, 1)

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(build_ring([]), build_ring(["a"]), [])
        self.assertEqual(diff, RebalanceDiff((), 0))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_from_single_node_to_another(self) -> None:
        diff = rebalance_diff(build_ring(["a"], 1), build_ring(["b"], 1), ["k1", "k2"])
        self.assertEqual(diff.moves, (KeyMove("k1", "a", "b"), KeyMove("k2", "a", "b")))
        self.assertEqual(diff.moved_fraction, 1.0)

    def test_invalid_inputs(self) -> None:
        ring = build_ring(["a"], 1)
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, build_ring([]), ["k"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, None, ["k"])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "k")


if __name__ == "__main__":
    unittest.main()
