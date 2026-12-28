import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_048 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    Move,
    assign,
    hash_key,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashKey(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"alpha").digest()[:8], "big")
        self.assertEqual(hash_key("alpha"), expected)

    def test_range_and_empty_string(self) -> None:
        for value in ("", "x", "ü" * 50):
            self.assertTrue(0 <= hash_key(value) < RING_SIZE)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"a"):
            with self.subTest(value=value), self.assertRaises(HashRingError):
                hash_key(value)


class TestHashRing(unittest.TestCase):
    def test_nodes_sorted_and_order_independent(self) -> None:
        ring = HashRing(["c", "a", "b"], replicas=3)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring, HashRing(("b", "c", "a"), replicas=3))
        self.assertEqual(ring.points, HashRing(["b", "a", "c"], replicas=3).points)

    def test_points_count_and_order(self) -> None:
        ring = HashRing(["a", "b"], replicas=5)
        self.assertEqual(len(ring.points), 10)
        self.assertEqual(list(ring.points), sorted(ring.points))
        self.assertIn((hash_key("a#0"), "a"), ring.points)
        self.assertIn((hash_key("b#4"), "b"), ring.points)

    def test_default_replicas(self) -> None:
        ring = HashRing(["a"])
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring.points), DEFAULT_REPLICAS)

    def test_replica_boundaries(self) -> None:
        self.assertEqual(len(HashRing(["a"], replicas=1).points), 1)
        self.assertEqual(HashRing([], replicas=MAX_REPLICAS).replicas, MAX_REPLICAS)

    def test_is_frozen(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.replicas = 2  # type: ignore[misc]

    def test_empty_ring(self) -> None:
        ring = HashRing()
        self.assertEqual((ring.nodes, ring.points), ((), ()))
        with self.assertRaises(HashRingError):
            ring.locate("k")

    def test_rejects_invalid_replicas(self) -> None:
        for replicas in (0, -1, MAX_REPLICAS + 1, True, 2.0, "3", None):
            with self.subTest(replicas=replicas), self.assertRaises(HashRingError):
                HashRing(["a"], replicas=replicas)

    def test_rejects_invalid_nodes(self) -> None:
        for nodes in ("ab", b"ab", None, 5, ["a", "a"], [""], ["  "], ["a", 1], [None]):
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                HashRing(nodes)


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(["only"], replicas=4)
        self.assertEqual({ring.locate(key) for key in KEYS}, {"only"})

    def test_key_maps_to_next_point_clockwise(self) -> None:
        ring = HashRing(["a", "b", "c"], replicas=10)
        for key in KEYS[:50]:
            position = hash_key(key)
            following = [point for point in ring.points if point[0] >= position]
            expected = (following or list(ring.points))[0][1]
            self.assertEqual(ring.locate(key), expected)

    def test_key_exactly_on_point_belongs_to_that_point(self) -> None:
        ring = HashRing(["a", "b", "c"], replicas=10)
        for node in ring.nodes:
            self.assertEqual(ring.locate(f"{node}#3"), node)

    def test_wraps_past_last_point(self) -> None:
        ring = HashRing(["a", "b"], replicas=2)
        last = ring.points[-1][0]
        wrapping = [key for key in KEYS if hash_key(key) > last]
        self.assertTrue(wrapping)
        for key in wrapping:
            self.assertEqual(ring.locate(key), ring.points[0][1])

    def test_placement_independent_of_node_order(self) -> None:
        ring = HashRing(["node-a", "node-b", "node-c"], replicas=50)
        first = [ring.locate(key) for key in KEYS]
        again = [HashRing(["node-c", "node-a", "node-b"], replicas=50).locate(key) for key in KEYS]
        self.assertEqual(first, again)

    def test_virtual_nodes_spread_load(self) -> None:
        ring = HashRing(["a", "b", "c", "d"], replicas=200)
        counts = {node: 0 for node in ring.nodes}
        for node in assign(ring, KEYS).values():
            counts[node] += 1
        self.assertTrue(all(60 <= count <= 190 for count in counts.values()), counts)

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(["a"]).locate(3)  # type: ignore[arg-type]


class TestAssign(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        ring = HashRing(["a", "b"], replicas=8)
        result = assign(ring, ["z", "m", "z", "a"])
        self.assertEqual(list(result), ["a", "m", "z"])
        self.assertEqual(result, {key: ring.locate(key) for key in ("a", "m", "z")})

    def test_empty_keys(self) -> None:
        self.assertEqual(assign(HashRing(["a"]), []), {})
        self.assertEqual(assign(HashRing(), []), {})

    def test_empty_ring_with_keys_fails(self) -> None:
        with self.assertRaises(HashRingError):
            assign(HashRing(), ["k"])

    def test_accepts_generators(self) -> None:
        ring = HashRing(["a", "b"])
        self.assertEqual(assign(ring, (key for key in KEYS)), assign(ring, KEYS))

    def test_rejects_bad_arguments(self) -> None:
        ring = HashRing(["a"])
        for keys in ("abc", b"abc", None, 7, ["ok", 1], [None]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                assign(ring, keys)
        with self.assertRaises(HashRingError):
            assign(["a"], ["k"])  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_have_no_moves(self) -> None:
        ring = HashRing(["a", "b", "c"])
        self.assertEqual(rebalance_diff(ring, HashRing(["c", "b", "a"]), KEYS), ())

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        old = HashRing(["a", "b", "c"])
        new = HashRing(["a", "b", "c", "d"])
        moves = rebalance_diff(old, new, KEYS)
        self.assertTrue(moves)
        self.assertTrue(all(move.target == "d" for move in moves))
        self.assertLess(len(moves), len(KEYS) // 2)
        before = assign(old, KEYS)
        self.assertTrue(all(move.source == before[move.key] for move in moves))

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = HashRing(["a", "b", "c", "d"])
        new = HashRing(["a", "b", "c"])
        moves = rebalance_diff(old, new, KEYS)
        owned_by_d = sorted(key for key, node in assign(old, KEYS).items() if node == "d")
        self.assertEqual([move.key for move in moves], owned_by_d)
        self.assertTrue(all(move.source == "d" and move.target != "d" for move in moves))

    def test_moves_sorted_by_key_and_deduplicated(self) -> None:
        moves = rebalance_diff(HashRing(["a"]), HashRing(["b"]), ["y", "x", "y"])
        self.assertEqual(moves, (Move("x", "a", "b"), Move("y", "a", "b")))

    def test_replica_change_is_a_rebalance(self) -> None:
        moves = rebalance_diff(HashRing(["a", "b"], replicas=1), HashRing(["a", "b"], replicas=100), KEYS)
        self.assertEqual(list(moves), sorted(moves, key=lambda move: move.key))
        self.assertTrue(all({move.source, move.target} == {"a", "b"} for move in moves))

    def test_empty_keys(self) -> None:
        self.assertEqual(rebalance_diff(HashRing(), HashRing(["a"]), []), ())

    def test_rejects_bad_arguments(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "abc")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, None, ["k"])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(), ring, ["k"])


if __name__ == "__main__":
    unittest.main()
