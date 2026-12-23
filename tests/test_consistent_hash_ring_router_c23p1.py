import hashlib
import unittest

from repo_ready.consistent_hash_ring_router_c23p1 import (
    HashRing,
    HashRingError,
    hash_key,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashRing(unittest.TestCase):
    def test_hash_key_is_sha256(self) -> None:
        self.assertEqual(
            hash_key("a"), int(hashlib.sha256(b"a").hexdigest(), 16)
        )

    def test_hash_key_invalid(self) -> None:
        with self.assertRaises(HashRingError):
            hash_key(1)  # type: ignore[arg-type]

    def test_deterministic_and_order_independent(self) -> None:
        a = HashRing(["n1", "n2", "n3"], vnodes=20)
        b = HashRing(["n3", "n1", "n2"], vnodes=20)
        self.assertEqual(a.route_many(KEYS), b.route_many(KEYS))
        self.assertEqual(a.nodes, ["n1", "n2", "n3"])
        self.assertEqual(len(a), 3)
        self.assertIn("n1", a)
        self.assertEqual(a.vnodes, 20)

    def test_single_node_gets_all(self) -> None:
        r = HashRing(["only"], vnodes=3)
        self.assertEqual(set(r.route_many(KEYS).values()), {"only"})

    def test_add_moves_keys_only_to_new_node(self) -> None:
        r = HashRing(["a", "b", "c"], vnodes=50)
        before = r.route_many(KEYS)
        r.add_node("d")
        after = r.route_many(KEYS)
        moved = [k for k in KEYS if before[k] != after[k]]
        self.assertTrue(moved)
        self.assertTrue(all(after[k] == "d" for k in moved))
        self.assertLess(len(moved), len(KEYS) * 0.6)

    def test_remove_moves_only_removed_keys(self) -> None:
        r = HashRing(["a", "b", "c", "d"], vnodes=50)
        before = r.route_many(KEYS)
        r.remove_node("d")
        after = r.route_many(KEYS)
        for k in KEYS:
            if before[k] != "d":
                self.assertEqual(before[k], after[k])
            else:
                self.assertNotEqual(after[k], "d")

    def test_distribution_uses_all_nodes(self) -> None:
        r = HashRing(["a", "b", "c"], vnodes=100)
        self.assertEqual(set(r.route_many(KEYS).values()), {"a", "b", "c"})

    def test_wraparound(self) -> None:
        r = HashRing(["a"], vnodes=1)
        self.assertEqual(r.get_node("anything"), "a")

    def test_errors(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing().get_node("k")
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(HashRingError):
                HashRing(vnodes=bad)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            HashRing("abc")
        with self.assertRaises(HashRingError):
            HashRing([""])
        with self.assertRaises(HashRingError):
            HashRing([1])  # type: ignore[list-item]
        with self.assertRaises(HashRingError):
            HashRing(["a", "a"])
        r = HashRing(["a"])
        with self.assertRaises(HashRingError):
            r.remove_node("zzz")
        with self.assertRaises(HashRingError):
            r.get_node(None)  # type: ignore[arg-type]

    def test_remove_last_then_empty(self) -> None:
        r = HashRing(["a"], vnodes=2)
        r.remove_node("a")
        self.assertEqual(len(r), 0)
        with self.assertRaises(HashRingError):
            r.get_node("k")


if __name__ == "__main__":
    unittest.main()
