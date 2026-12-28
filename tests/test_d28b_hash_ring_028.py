import unittest

from repo_ready.d28b_hash_ring_028 import (
    MAX_REPLICAS,
    MAX_WEIGHT,
    RING_SIZE,
    HashRingError,
    KeyMove,
    RingNode,
    build_ring,
    hash_point,
    node_loads,
    place_keys,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class HashPointTests(unittest.TestCase):
    def test_is_deterministic_and_in_range(self) -> None:
        self.assertEqual(hash_point("alpha"), hash_point("alpha"))
        self.assertNotEqual(hash_point("alpha"), hash_point("beta"))
        for label in ("", "alpha", "ünïcødé"):
            self.assertTrue(0 <= hash_point(label) < RING_SIZE)

    def test_known_value(self) -> None:
        # First 8 bytes of sha256(b"abc").
        self.assertEqual(hash_point("abc"), 0xBA7816BF8F01CFEA)


class RingNodeTests(unittest.TestCase):
    def test_defaults_to_weight_one(self) -> None:
        self.assertEqual(RingNode("a").weight, 1)

    def test_weight_boundaries(self) -> None:
        self.assertEqual(RingNode("a", MAX_WEIGHT).weight, MAX_WEIGHT)
        for weight in (0, -1, MAX_WEIGHT + 1):
            with self.assertRaises(HashRingError):
                RingNode("a", weight)

    def test_rejects_non_integer_weight(self) -> None:
        for weight in (True, 1.0, "1", None):
            with self.assertRaises(HashRingError):
                RingNode("a", weight)  # type: ignore[arg-type]

    def test_rejects_bad_names(self) -> None:
        for name in ("", "   ", None, 3, b"a"):
            with self.assertRaises(HashRingError):
                RingNode(name)  # type: ignore[arg-type]


class BuildRingTests(unittest.TestCase):
    def test_vnode_count_and_order(self) -> None:
        ring = build_ring([RingNode("a", 2), "b"], replicas=8)
        self.assertEqual(len(ring.vnodes), 24)
        self.assertEqual(list(ring.vnodes), sorted(ring.vnodes))
        counts = {name: sum(v.node == name for v in ring.vnodes) for name in ring.node_names}
        self.assertEqual(counts, {"a": 16, "b": 8})

    def test_input_order_does_not_matter(self) -> None:
        first = build_ring(["c", "a", "b"], replicas=4)
        second = build_ring(["b", "c", "a"], replicas=4)
        self.assertEqual(first, second)
        self.assertEqual(first.node_names, ("a", "b", "c"))

    def test_accepts_generators(self) -> None:
        ring = build_ring((name for name in ["x", "y"]), replicas=2)
        self.assertEqual(ring.node_names, ("x", "y"))

    def test_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual(ring.vnodes, ())
        self.assertEqual(ring.node_names, ())
        with self.assertRaises(HashRingError):
            ring.locate("k")

    def test_replica_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], replicas=1).vnodes), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)
        for replicas in (0, -5, MAX_REPLICAS + 1):
            with self.assertRaises(HashRingError):
                build_ring(["a"], replicas=replicas)

    def test_rejects_non_integer_replicas(self) -> None:
        for replicas in (True, 2.0, "4", None):
            with self.assertRaises(HashRingError):
                build_ring(["a"], replicas=replicas)  # type: ignore[arg-type]

    def test_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            build_ring(["a", RingNode("a", 3)])

    def test_rejects_malformed_nodes(self) -> None:
        for nodes in ("ab", b"ab", [1], [None], [""], [("a", 1)]):
            with self.assertRaises(HashRingError):
                build_ring(nodes)  # type: ignore[arg-type]


class LocateTests(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], replicas=3)
        self.assertEqual(set(place_keys(ring, KEYS).values()), {"only"})

    def test_matches_clockwise_successor(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=16)
        for key in KEYS[:50]:
            point = hash_point(key)
            successors = [v for v in ring.vnodes if v.point >= point]
            expected = (successors[0] if successors else ring.vnodes[0]).node
            self.assertEqual(ring.locate(key), expected)

    def test_exact_point_and_wraparound(self) -> None:
        ring = build_ring(["a", "b"], replicas=1)
        low, high = ring.vnodes
        self.assertEqual(ring.locate("a#0"), "a")
        self.assertEqual(ring.locate("b#0"), "b")
        for key in KEYS:
            point = hash_point(key)
            expected = high.node if low.point < point <= high.point else low.node
            self.assertEqual(ring.locate(key), expected)

    def test_rejects_bad_keys(self) -> None:
        ring = build_ring(["a"])
        for key in ("", " ", None, 5):
            with self.assertRaises(HashRingError):
                ring.locate(key)  # type: ignore[arg-type]


class PlaceKeysTests(unittest.TestCase):
    def test_sorted_deduplicated_and_stable(self) -> None:
        ring = build_ring(["a", "b", "c"])
        placement = place_keys(ring, ["k3", "k1", "k2", "k1"])
        self.assertEqual(list(placement), ["k1", "k2", "k3"])
        self.assertEqual(placement, place_keys(build_ring(["c", "b", "a"]), ["k2", "k3", "k1"]))

    def test_empty_keys(self) -> None:
        self.assertEqual(place_keys(build_ring(["a"]), []), {})
        self.assertEqual(place_keys(build_ring([]), []), {})

    def test_rejects_malformed_keys(self) -> None:
        ring = build_ring(["a"])
        for keys in ("abc", b"abc", ["ok", ""], ["ok", 1]):
            with self.assertRaises(HashRingError):
                place_keys(ring, keys)  # type: ignore[arg-type]

    def test_node_loads_lists_every_node(self) -> None:
        ring = build_ring(["a", "b", "c", "d"], replicas=128)
        loads = node_loads(ring, KEYS)
        self.assertEqual(list(loads), ["a", "b", "c", "d"])
        self.assertEqual(sum(loads.values()), len(KEYS))
        for count in loads.values():
            self.assertGreater(count, 50)
        self.assertEqual(node_loads(build_ring(["a", "b"]), []), {"a": 0, "b": 0})

    def test_weight_shifts_load(self) -> None:
        ring = build_ring([RingNode("heavy", 4), "light"], replicas=64)
        loads = node_loads(ring, KEYS)
        self.assertGreater(loads["heavy"], loads["light"] * 2)


class RebalanceDiffTests(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b"])
        diff = rebalance_diff(ring, ring, KEYS)
        self.assertEqual(diff.moves, ())
        self.assertEqual(diff.unchanged, len(KEYS))
        self.assertEqual(diff.total, len(KEYS))

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertGreater(diff.moved, 0)
        self.assertLess(diff.moved, len(KEYS) // 2)
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertEqual([m.key for m in diff.moves], sorted(m.key for m in diff.moves))
        self.assertEqual(diff.moved + diff.unchanged, len(KEYS))

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b"])
        owned_by_c = [k for k, owner in place_keys(before, KEYS).items() if owner == "c"]
        diff = rebalance_diff(before, after, KEYS)
        self.assertEqual([m.key for m in diff.moves], owned_by_c)
        self.assertTrue(all(m.source == "c" and m.target in {"a", "b"} for m in diff.moves))

    def test_empty_rings_use_none(self) -> None:
        empty = build_ring([])
        full = build_ring(["a"])
        self.assertEqual(
            rebalance_diff(empty, full, ["x", "y"]).moves,
            (KeyMove("x", None, "a"), KeyMove("y", None, "a")),
        )
        self.assertEqual(rebalance_diff(full, empty, ["x"]).moves, (KeyMove("x", "a", None),))
        both_empty = rebalance_diff(empty, empty, ["x"])
        self.assertEqual((both_empty.moved, both_empty.unchanged), (0, 1))

    def test_empty_keys_and_duplicates(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(rebalance_diff(ring, build_ring(["b"]), []).total, 0)
        diff = rebalance_diff(ring, build_ring(["b"]), ["k", "k"])
        self.assertEqual(diff.moves, (KeyMove("k", "a", "b"),))

    def test_is_deterministic(self) -> None:
        before = build_ring(["a", "b"])
        after = build_ring([RingNode("a", 2), "b", "c"])
        self.assertEqual(rebalance_diff(before, after, KEYS), rebalance_diff(before, after, reversed(KEYS)))

    def test_rejects_malformed_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "abc")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
