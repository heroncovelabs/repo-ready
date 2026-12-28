import unittest

from repo_ready.d28b_hash_ring_128 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    Move,
    RebalanceDiff,
    VirtualNode,
    hash_key,
    rebalance,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashKey(unittest.TestCase):
    def test_is_stable_and_in_range(self) -> None:
        self.assertEqual(hash_key("alpha"), hash_key("alpha"))
        self.assertNotEqual(hash_key("alpha"), hash_key("beta"))
        for key in ("", "alpha", "ünïcödé", "x" * 10_000):
            with self.subTest(key=key[:10]):
                self.assertTrue(0 <= hash_key(key) < RING_SIZE)

    def test_known_value(self) -> None:
        # Pin the hash so placement never silently changes between releases.
        self.assertEqual(hash_key(""), int("cae66941d9efbd404e4d88758ea67670", 16))

    def test_rejects_non_string(self) -> None:
        for key in (None, 1, b"alpha", ["alpha"]):
            with self.subTest(key=key), self.assertRaises(HashRingError):
                hash_key(key)


class TestHashRing(unittest.TestCase):
    def test_defaults_and_normalization(self) -> None:
        ring = HashRing(("c", "a", "b"))
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring.vnodes), 3 * DEFAULT_REPLICAS)
        self.assertEqual(ring, HashRing(["b", "c", "a"]))

    def test_vnodes_are_sorted_by_position(self) -> None:
        ring = HashRing(("a", "b"), replicas=8)
        positions = [vnode.position for vnode in ring.vnodes]
        self.assertEqual(positions, sorted(positions))
        self.assertIn(VirtualNode(hash_key("a#0"), "a", 0), ring.vnodes)
        self.assertEqual({(v.node, v.replica) for v in ring.vnodes}, {(n, r) for n in "ab" for r in range(8)})

    def test_locate_is_deterministic(self) -> None:
        first = HashRing(("n1", "n2", "n3"))
        second = HashRing(("n3", "n1", "n2"))
        for key in KEYS:
            self.assertEqual(first.locate(key), second.locate(key))

    def test_locate_uses_next_vnode_and_wraps(self) -> None:
        ring = HashRing(("a", "b", "c"), replicas=4)
        for key in KEYS[:100]:
            position = hash_key(key)
            owner = next((v for v in ring.vnodes if v.position >= position), ring.vnodes[0])
            self.assertEqual(ring.locate(key), owner.node)

    def test_exact_vnode_position_belongs_to_that_vnode(self) -> None:
        ring = HashRing(("a", "b"), replicas=2)
        # The key "b#1" hashes exactly onto the vnode for replica 1 of "b".
        self.assertEqual(ring.locate("b#1"), "b")

    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(("only",), replicas=1)
        self.assertEqual(set(ring.assign(KEYS).values()), {"only"})

    def test_assign_is_sorted_and_deduplicated(self) -> None:
        ring = HashRing(("a", "b"))
        result = ring.assign(["z", "a", "m", "a"])
        self.assertEqual(list(result), ["a", "m", "z"])
        self.assertEqual(result, {key: ring.locate(key) for key in ("a", "m", "z")})
        self.assertEqual(ring.assign([]), {})
        self.assertEqual(ring.assign(iter(["k"])), {"k": ring.locate("k")})

    def test_distribution_uses_every_node(self) -> None:
        ring = HashRing(("a", "b", "c", "d"))
        counts: dict[str, int] = {}
        for node in ring.assign(KEYS).values():
            counts[node] = counts.get(node, 0) + 1
        self.assertEqual(set(counts), {"a", "b", "c", "d"})
        self.assertTrue(all(count > len(KEYS) // 10 for count in counts.values()), counts)

    def test_replica_boundaries(self) -> None:
        self.assertEqual(len(HashRing(("a",), replicas=1).vnodes), 1)
        self.assertEqual(len(HashRing(("a",), replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)

    def test_empty_ring(self) -> None:
        ring = HashRing()
        self.assertEqual(ring.nodes, ())
        self.assertEqual(ring.vnodes, ())
        self.assertEqual(ring.assign([]), {})
        with self.assertRaises(HashRingError):
            ring.locate("key")

    def test_with_nodes_keeps_replicas(self) -> None:
        ring = HashRing(("a",), replicas=5).with_nodes(["b", "a"])
        self.assertEqual(ring, HashRing(("a", "b"), replicas=5))

    def test_is_immutable(self) -> None:
        ring = HashRing(("a",))
        with self.assertRaises(AttributeError):
            ring.nodes = ("b",)

    def test_rejects_bad_nodes(self) -> None:
        cases = ["ab", b"ab", None, 3, ("a", "a"), ("",), (" a",), ("a\n",), ("a", 1), (None,)]
        for nodes in cases:
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                HashRing(nodes)

    def test_rejects_bad_replicas(self) -> None:
        for replicas in (0, -1, MAX_REPLICAS + 1, True, 2.0, "4", None):
            with self.subTest(replicas=replicas), self.assertRaises(HashRingError):
                HashRing(("a",), replicas=replicas)

    def test_rejects_bad_keys(self) -> None:
        ring = HashRing(("a",))
        for keys in ("abc", b"abc", None, 5, ["a", 1], [None]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                ring.assign(keys)
        with self.assertRaises(HashRingError):
            ring.locate(7)


class TestRebalance(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = HashRing(("a", "b", "c"))
        diff = rebalance(ring, HashRing(("c", "b", "a")), KEYS)
        self.assertEqual(diff, RebalanceDiff((), len(KEYS)))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = HashRing(("a", "b", "c"))
        after = before.with_nodes(("a", "b", "c", "d"))
        diff = rebalance(before, after, KEYS)
        self.assertTrue(diff.moves)
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertEqual(diff.total, len(KEYS))
        self.assertLess(diff.moved_fraction, 0.5)
        moved = {move.key for move in diff.moves}
        self.assertEqual(moved, {key for key, node in after.assign(KEYS).items() if node == "d"})

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = HashRing(("a", "b", "c"))
        after = before.with_nodes(("a", "c"))
        diff = rebalance(before, after, KEYS)
        owned_by_b = {key for key, node in before.assign(KEYS).items() if node == "b"}
        self.assertEqual({move.key for move in diff.moves}, owned_by_b)
        self.assertTrue(all(move.source == "b" and move.target in {"a", "c"} for move in diff.moves))

    def test_moves_are_sorted_and_keys_deduplicated(self) -> None:
        before = HashRing(("a",))
        after = HashRing(("b",))
        diff = rebalance(before, after, ["z", "y", "z"])
        self.assertEqual(diff.moves, (Move("y", "a", "b"), Move("z", "a", "b")))
        self.assertEqual((diff.unchanged, diff.total, diff.moved_fraction), (0, 2, 1.0))

    def test_no_keys(self) -> None:
        diff = rebalance(HashRing(), HashRing(("a",)), [])
        self.assertEqual(diff, RebalanceDiff((), 0))
        self.assertEqual((diff.total, diff.moved_fraction), (0, 0.0))

    def test_rejects_bad_inputs(self) -> None:
        ring = HashRing(("a",))
        cases = [
            (None, ring, ["k"]),
            (ring, {"a": 1}, ["k"]),
            (ring, ring, "k"),
            (ring, ring, [1]),
            (HashRing(), ring, ["k"]),
            (ring, HashRing(), ["k"]),
        ]
        for before, after, keys in cases:
            with self.subTest(before=before, after=after, keys=keys), self.assertRaises(HashRingError):
                rebalance(before, after, keys)


if __name__ == "__main__":
    unittest.main()
