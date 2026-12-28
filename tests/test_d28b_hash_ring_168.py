import unittest

from repo_ready.d28b_hash_ring_168 import (
    HashRing,
    HashRingError,
    Node,
    hash_point,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(300)]


class TestHashRing(unittest.TestCase):
    def test_hash_point_is_stable(self) -> None:
        self.assertEqual(hash_point("a"), hash_point("a"))
        self.assertNotEqual(hash_point("a"), hash_point("b"))
        self.assertLess(hash_point("a"), 2**64)

    def test_deterministic_and_order_independent(self) -> None:
        a = HashRing(["n1", "n2", "n3"], vnodes=20)
        b = HashRing(["n3", "n1", "n2"], vnodes=20)
        self.assertEqual(a.assign(KEYS), b.assign(KEYS))
        self.assertEqual(a.nodes, b.nodes)

    def test_all_nodes_used_and_valid(self) -> None:
        ring = HashRing(["n1", "n2", "n3"], vnodes=50)
        self.assertEqual(set(ring.assign(KEYS).values()), {"n1", "n2", "n3"})

    def test_single_node(self) -> None:
        ring = HashRing([Node("only")], vnodes=1)
        self.assertEqual(ring.lookup("x"), "only")
        self.assertEqual(len(ring), 1)

    def test_weight_shifts_load(self) -> None:
        ring = HashRing([Node("big", 8), Node("small", 1)], vnodes=30)
        owners = list(ring.assign(KEYS).values())
        self.assertGreater(owners.count("big"), owners.count("small"))

    def test_lookup_n(self) -> None:
        ring = HashRing(["a", "b", "c"], vnodes=10)
        got = ring.lookup_n("k", 3)
        self.assertEqual(sorted(got), ["a", "b", "c"])
        self.assertEqual(got[0], ring.lookup("k"))
        self.assertEqual(ring.lookup_n("k", 2), got[:2])

    def test_lookup_n_errors(self) -> None:
        ring = HashRing(["a"], vnodes=2)
        for count in (0, -1, 2, True, "1"):
            with self.subTest(count=count), self.assertRaises(HashRingError):
                ring.lookup_n("k", count)

    def test_empty_ring(self) -> None:
        ring = HashRing([])
        self.assertEqual(len(ring), 0)
        with self.assertRaises(HashRingError):
            ring.lookup("k")
        self.assertEqual(ring.assign([]), {})

    def test_invalid_construction(self) -> None:
        bad = [
            dict(nodes="abc"),
            dict(nodes=[""]),
            dict(nodes=[3]),
            dict(nodes=["a", "a"]),
            dict(nodes=[Node("a", 0)]),
            dict(nodes=[Node("a", 1001)]),
            dict(nodes=[Node("a", True)]),
            dict(nodes=[Node("a", 1.5)]),
            dict(nodes=["a"], vnodes=0),
            dict(nodes=["a"], vnodes=10_001),
            dict(nodes=["a"], vnodes=True),
            dict(nodes=["a"], vnodes="5"),
            dict(nodes=None),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(HashRingError):
                HashRing(**kwargs)

    def test_boundary_values_accepted(self) -> None:
        HashRing([Node("a", 1)], vnodes=1)
        HashRing([Node("a", 1000)], vnodes=1)
        HashRing(["a"], vnodes=10_000)

    def test_invalid_keys(self) -> None:
        ring = HashRing(["a"], vnodes=2)
        for key in ("", None, 5, "\ud800"):
            with self.subTest(key=key), self.assertRaises(HashRingError):
                ring.lookup(key)
        with self.assertRaises(HashRingError):
            ring.assign("abc")


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = HashRing(["a", "b"], vnodes=20)
        diff = rebalance_diff(ring, HashRing(["b", "a"], vnodes=20), KEYS)
        self.assertEqual(diff.moved, ())
        self.assertEqual(diff.unchanged, len(KEYS))
        self.assertEqual(diff.moved_ratio, 0.0)

    def test_adding_node_only_moves_to_new_node(self) -> None:
        old = HashRing(["a", "b", "c"], vnodes=40)
        new = HashRing(["a", "b", "c", "d"], vnodes=40)
        diff = rebalance_diff(old, new, KEYS)
        self.assertTrue(diff.moved)
        self.assertLess(len(diff.moved), len(KEYS))
        self.assertTrue(all(dst == "d" for _, _, dst in diff.moved))
        self.assertEqual(diff.total, len(KEYS))
        self.assertEqual(diff.unchanged + len(diff.moved), diff.total)
        self.assertEqual([m[0] for m in diff.moved], sorted(m[0] for m in diff.moved))

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = HashRing(["a", "b", "c"], vnodes=40)
        new = HashRing(["a", "b"], vnodes=40)
        diff = rebalance_diff(old, new, KEYS)
        self.assertTrue(all(src == "c" for _, src, _ in diff.moved))

    def test_duplicates_and_empty_keys(self) -> None:
        old = HashRing(["a"], vnodes=2)
        new = HashRing(["b"], vnodes=2)
        diff = rebalance_diff(old, new, ["x", "x", "y"])
        self.assertEqual(diff.total, 2)
        self.assertEqual(len(diff.moved), 2)
        self.assertEqual(rebalance_diff(old, new, []).total, 0)
        self.assertEqual(rebalance_diff(old, new, []).moved_ratio, 0.0)

    def test_errors(self) -> None:
        ring = HashRing(["a"], vnodes=2)
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, HashRing([]), ["k"])
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing([]), ring, ["k"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, "x", ["k"])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "key")


if __name__ == "__main__":
    unittest.main()
