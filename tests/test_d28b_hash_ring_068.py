import unittest

from repo_ready.d28b_hash_ring_068 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    VirtualNode,
    build_ring,
    node_loads,
    place_keys,
    rebalance_diff,
    ring_position,
)

KEYS = [f"k{i}" for i in range(10)]
MANY_KEYS = [f"user:{i}" for i in range(1000)]


class TestRingPosition(unittest.TestCase):
    def test_pinned_values(self) -> None:
        self.assertEqual(ring_position(""), 16406829232824261652)
        self.assertEqual(ring_position("a"), 14598278634844962250)

    def test_fits_in_64_bits(self) -> None:
        for label in ("", "a", "node#0", "ünïcode"):
            with self.subTest(label=label):
                self.assertTrue(0 <= ring_position(label) < 2**64)

    def test_rejects_non_string(self) -> None:
        for label in (None, 1, b"a"):
            with self.subTest(label=label), self.assertRaises(HashRingError):
                ring_position(label)


class TestBuildRing(unittest.TestCase):
    def test_vnodes_are_sorted_and_pinned(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=2)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(
            [(v.node, v.replica) for v in ring.vnodes],
            [("b", 0), ("c", 0), ("b", 1), ("a", 1), ("a", 0), ("c", 1)],
        )
        self.assertEqual(ring.vnodes[0], VirtualNode(770482745491775077, "b", 0))
        self.assertEqual(list(ring.vnodes), sorted(ring.vnodes))

    def test_default_replicas(self) -> None:
        ring = build_ring(["a", "b"])
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring.vnodes), 2 * DEFAULT_REPLICAS)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["c", "a", "b"]), build_ring(("a", "b", "c")))
        self.assertEqual(build_ring(iter(["b", "a"])), HashRing(nodes=("a", "b")))

    def test_replica_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], replicas=1).vnodes), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)

    def test_is_immutable(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(AttributeError):
            ring.replicas = 2

    def test_rejects_bad_nodes(self) -> None:
        cases = [[], "abc", b"abc", None, 5, [""], ["  "], [" a"], ["a\n"], ["a", "a"], ["a", 1], [None]]
        for nodes in cases:
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                build_ring(nodes)

    def test_direct_construction_is_validated(self) -> None:
        for kwargs in ({"nodes": ()}, {"nodes": "ab"}, {"nodes": ("a",), "replicas": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(HashRingError):
                HashRing(**kwargs)

    def test_rejects_bad_replicas(self) -> None:
        for replicas in (0, -1, MAX_REPLICAS + 1, True, 2.0, "4", None):
            with self.subTest(replicas=replicas), self.assertRaises(HashRingError):
                build_ring(["a"], replicas=replicas)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(HashRingError, ValueError))


class TestPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = build_ring(["a", "b", "c"], replicas=2)

    def test_pinned_placement(self) -> None:
        self.assertEqual(
            place_keys(self.ring, KEYS),
            {"k0": "c", "k1": "a", "k2": "b", "k3": "b", "k4": "a",
             "k5": "a", "k6": "b", "k7": "b", "k8": "a", "k9": "c"},
        )

    def test_locate_matches_first_vnode_at_or_after_key(self) -> None:
        for key in MANY_KEYS[:200]:
            position = ring_position(key)
            owner = next((v for v in self.ring.vnodes if v.position >= position), self.ring.vnodes[0])
            self.assertEqual(self.ring.locate(key), owner.node)

    def test_wraps_around_past_last_vnode(self) -> None:
        last = self.ring.vnodes[-1].position
        key = next(k for k in MANY_KEYS if ring_position(k) > last)
        self.assertEqual(self.ring.locate(key), self.ring.vnodes[0].node)

    def test_key_on_vnode_position_maps_to_that_vnode(self) -> None:
        ring = build_ring(["a", "b"], replicas=3)
        vnode = next(v for v in ring.vnodes if v.node == "b")
        self.assertEqual(ring.locate(f"{vnode.node}#{vnode.replica}"), "b")

    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], replicas=1)
        self.assertEqual(set(place_keys(ring, MANY_KEYS).values()), {"only"})

    def test_placement_is_sorted_and_deterministic(self) -> None:
        placement = place_keys(self.ring, reversed(KEYS))
        self.assertEqual(list(placement), sorted(KEYS))
        self.assertEqual(placement, place_keys(build_ring(["c", "b", "a"], replicas=2), KEYS))

    def test_empty_keys(self) -> None:
        self.assertEqual(place_keys(self.ring, []), {})
        self.assertEqual(node_loads(self.ring, []), {"a": 0, "b": 0, "c": 0})

    def test_empty_string_key_is_allowed(self) -> None:
        self.assertIn(self.ring.locate(""), self.ring.nodes)

    def test_node_loads(self) -> None:
        loads = node_loads(build_ring(["a", "b", "c"]), MANY_KEYS)
        self.assertEqual(loads, {"a": 382, "b": 233, "c": 385})
        self.assertEqual(sum(loads.values()), len(MANY_KEYS))

    def test_rejects_bad_keys(self) -> None:
        for keys in ("k1", b"k1", None, 3, ["k", "k"], ["k", 1], [None]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                place_keys(self.ring, keys)

    def test_rejects_bad_ring_or_key(self) -> None:
        with self.assertRaises(HashRingError):
            place_keys({"a": 1}, KEYS)
        with self.assertRaises(HashRingError):
            node_loads(None, KEYS)
        with self.assertRaises(HashRingError):
            self.ring.locate(7)


class TestRebalanceDiff(unittest.TestCase):
    def test_pinned_diff_when_adding_node(self) -> None:
        before = build_ring(["a", "b", "c"], replicas=2)
        after = build_ring(["a", "b", "c", "d"], replicas=2)
        self.assertEqual(
            rebalance_diff(before, after, KEYS),
            RebalanceDiff(
                moves=(KeyMove("k0", "c", "d"), KeyMove("k6", "b", "d"), KeyMove("k9", "c", "d")),
                total_keys=10,
            ),
        )

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        diff = rebalance_diff(build_ring(["a", "b", "c"]), build_ring(["a", "b", "c", "d"]), MANY_KEYS)
        self.assertEqual({move.target for move in diff.moves}, {"d"})
        self.assertEqual(diff.moved_keys, 263)
        self.assertAlmostEqual(diff.moved_fraction, 0.263)

    def test_removing_node_only_moves_its_keys(self) -> None:
        before, after = build_ring(["a", "b", "c"]), build_ring(["a", "c"])
        diff = rebalance_diff(before, after, MANY_KEYS)
        self.assertEqual({move.source for move in diff.moves}, {"b"})
        self.assertEqual(diff.moved_keys, node_loads(before, MANY_KEYS)["b"])

    def test_moves_sorted_by_key(self) -> None:
        diff = rebalance_diff(build_ring(["a", "b"]), build_ring(["a", "b", "c"]), reversed(MANY_KEYS))
        keys = [move.key for move in diff.moves]
        self.assertEqual(keys, sorted(keys))

    def test_identical_rings_and_empty_keys(self) -> None:
        ring = build_ring(["a", "b"])
        self.assertEqual(rebalance_diff(ring, ring, MANY_KEYS), RebalanceDiff(moves=(), total_keys=1000))
        empty = rebalance_diff(ring, build_ring(["c"]), [])
        self.assertEqual((empty.moves, empty.total_keys, empty.moved_fraction), ((), 0, 0.0))

    def test_disjoint_rings_move_everything(self) -> None:
        diff = rebalance_diff(build_ring(["a"]), build_ring(["b"]), KEYS)
        self.assertEqual(diff.moved_fraction, 1.0)

    def test_rejects_bad_inputs(self) -> None:
        ring = build_ring(["a"])
        for args in ((None, ring, KEYS), (ring, "ring", KEYS), (ring, ring, "k"), (ring, ring, ["k", "k"])):
            with self.subTest(args=args), self.assertRaises(HashRingError):
                rebalance_diff(*args)


if __name__ == "__main__":
    unittest.main()
