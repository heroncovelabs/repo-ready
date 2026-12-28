import unittest

from repo_ready.d28b_hash_ring_008 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    VirtualNode,
    build_ring,
    hash_position,
    place_keys,
    rebalance_diff,
)

KEYS = [f"user:{i}" for i in range(500)]


class TestHashPosition(unittest.TestCase):
    def test_known_value_and_range(self) -> None:
        # First eight bytes of sha256(b"") = e3b0c44298fc1c14...
        self.assertEqual(hash_position(""), 0xE3B0C44298FC1C14)
        for text in ("a", "node\x000", "ключ"):
            with self.subTest(text=text):
                self.assertTrue(0 <= hash_position(text) < RING_SIZE)

    def test_rejects_non_string(self) -> None:
        for value in (b"a", 1, None):
            with self.subTest(value=value), self.assertRaises(HashRingError):
                hash_position(value)


class TestBuildRing(unittest.TestCase):
    def test_virtual_nodes_are_sorted_and_complete(self) -> None:
        ring = build_ring(["b", "a"], replicas=3)
        self.assertIsInstance(ring, HashRing)
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(ring.replicas, 3)
        self.assertEqual(len(ring.vnodes), 6)
        self.assertEqual(list(ring.vnodes), sorted(ring.vnodes))
        self.assertEqual(
            sorted((v.node, v.replica) for v in ring.vnodes),
            [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)],
        )
        self.assertIn(VirtualNode(hash_position("a\x000"), "a", 0), ring.vnodes)

    def test_independent_of_input_order(self) -> None:
        self.assertEqual(build_ring(["x", "y", "z"]), build_ring(("z", "x", "y")))
        self.assertEqual(build_ring(iter(["x", "y"])), build_ring(["y", "x"]))

    def test_defaults_and_boundaries(self) -> None:
        self.assertEqual(build_ring(["a"]).replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(build_ring(["a"], replicas=1).vnodes), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)

    def test_rejects_bad_replicas(self) -> None:
        for replicas in (0, -1, MAX_REPLICAS + 1, True, 2.0, "3", None):
            with self.subTest(replicas=replicas), self.assertRaises(HashRingError):
                build_ring(["a"], replicas=replicas)

    def test_rejects_bad_nodes(self) -> None:
        cases = [
            [],
            "ab",
            b"ab",
            None,
            5,
            [""],
            ["  "],
            [" a"],
            ["a "],
            ["a\nb"],
            ["a\x00b"],
            [1],
            [None],
            ["a", "a"],
        ]
        for nodes in cases:
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                build_ring(nodes)

    def test_ring_is_immutable(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(AttributeError):
            ring.replicas = 2  # type: ignore[misc]


class TestLocateAndPlace(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], replicas=2)
        self.assertEqual(set(place_keys(ring, KEYS).values()), {"only"})

    def test_key_maps_to_next_virtual_node_with_wraparound(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=4)
        for key in ["", "k", *KEYS[:50]]:
            with self.subTest(key=key):
                position = hash_position(key)
                following = [v for v in ring.vnodes if v.position >= position]
                expected = (following or list(ring.vnodes))[0].node
                self.assertEqual(ring.locate(key), expected)

    def test_exact_vnode_position_belongs_to_that_vnode(self) -> None:
        ring = build_ring(["a", "b"], replicas=8)
        # The key "a\x000" hashes to exactly the position of vnode ("a", 0).
        self.assertEqual(ring.locate("a\x000"), "a")

    def test_place_keys_is_sorted_and_deterministic(self) -> None:
        ring = build_ring(["a", "b", "c"])
        placement = place_keys(ring, reversed(KEYS))
        self.assertEqual(list(placement), sorted(KEYS))
        self.assertEqual(placement, place_keys(build_ring(["c", "b", "a"]), KEYS))
        self.assertEqual(set(placement.values()), {"a", "b", "c"})

    def test_virtual_nodes_spread_load(self) -> None:
        ring = build_ring(["a", "b", "c", "d"], replicas=128)
        counts = {node: 0 for node in ring.nodes}
        for node in place_keys(ring, [f"k{i}" for i in range(4000)]).values():
            counts[node] += 1
        for node, count in counts.items():
            with self.subTest(node=node):
                self.assertTrue(600 < count < 1400, counts)

    def test_empty_keys(self) -> None:
        self.assertEqual(place_keys(build_ring(["a"]), []), {})

    def test_rejects_bad_keys(self) -> None:
        ring = build_ring(["a"])
        for keys in ("abc", b"abc", None, 3, [1], ["a", None], ["a", "a"]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                place_keys(ring, keys)
        with self.assertRaises(HashRingError):
            ring.locate(7)  # type: ignore[arg-type]

    def test_rejects_bad_ring(self) -> None:
        empty = HashRing(nodes=(), replicas=1, vnodes=())
        for ring in (None, {"nodes": ["a"]}, empty):
            with self.subTest(ring=ring), self.assertRaises(HashRingError):
                place_keys(ring, ["k"])  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b"])
        diff = rebalance_diff(ring, build_ring(["b", "a"]), KEYS)
        self.assertEqual(diff, RebalanceDiff(moves=(), unchanged=len(KEYS)))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertTrue(diff.moves)
        self.assertEqual({move.target for move in diff.moves}, {"d"})
        self.assertEqual(diff.total, len(KEYS))
        self.assertEqual([m.key for m in diff.moves], sorted(m.key for m in diff.moves))
        self.assertLess(diff.moved_fraction, 0.5)
        placement = place_keys(before, KEYS)
        for move in diff.moves:
            self.assertEqual(move.source, placement[move.key])

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "c"])
        diff = rebalance_diff(before, after, KEYS)
        owned_by_b = sorted(k for k, node in place_keys(before, KEYS).items() if node == "b")
        self.assertEqual([m.key for m in diff.moves], owned_by_b)
        self.assertEqual({m.source for m in diff.moves}, {"b"})
        self.assertEqual(diff.unchanged, len(KEYS) - len(owned_by_b))

    def test_move_details(self) -> None:
        before = build_ring(["a"])
        after = build_ring(["b"])
        diff = rebalance_diff(before, after, ["k2", "k1"])
        self.assertEqual(diff.moves, (KeyMove("k1", "a", "b"), KeyMove("k2", "a", "b")))
        self.assertEqual(diff.moved_fraction, 1.0)

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(build_ring(["a"]), build_ring(["b"]), [])
        self.assertEqual((diff.moves, diff.unchanged, diff.total, diff.moved_fraction), ((), 0, 0, 0.0))

    def test_is_deterministic(self) -> None:
        args = (build_ring(["a", "b"], replicas=16), build_ring(["a", "b", "c"], replicas=16))
        self.assertEqual(rebalance_diff(*args, KEYS), rebalance_diff(*args, list(reversed(KEYS))))

    def test_rejects_bad_inputs(self) -> None:
        ring = build_ring(["a"])
        for before, after, keys in ((None, ring, []), (ring, "ring", []), (ring, ring, "k"), (ring, ring, ["k", "k"])):
            with self.subTest(before=before, after=after, keys=keys), self.assertRaises(HashRingError):
                rebalance_diff(before, after, keys)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
