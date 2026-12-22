import hashlib
import unittest

from repo_ready.consistent_hash_ring_router import (
    ConsistentHashRing,
    HashRingError,
    hash_position,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestRing(unittest.TestCase):
    def test_hash_position_is_sha256(self) -> None:
        expect = int.from_bytes(hashlib.sha256(b"abc").digest(), "big")
        self.assertEqual(hash_position("abc"), expect)

    def test_deterministic_and_order_independent(self) -> None:
        a = ConsistentHashRing(["a", "b", "c"], vnodes=20)
        b = ConsistentHashRing(["c", "a", "b"], vnodes=20)
        self.assertEqual(a.assign(KEYS), b.assign(KEYS))
        self.assertEqual(a.nodes, ("a", "b", "c"))
        self.assertEqual(len(a), 3)
        self.assertIn("a", a)

    def test_minimal_movement_on_add(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], vnodes=50)
        before = ring.assign(KEYS)
        ring.add_node("d")
        after = ring.assign(KEYS)
        moved = [k for k in KEYS if before[k] != after[k]]
        self.assertTrue(moved)
        self.assertTrue(all(after[k] == "d" for k in moved))
        self.assertLess(len(moved), len(KEYS) * 0.5)

    def test_minimal_movement_on_remove(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=50)
        before = ring.assign(KEYS)
        ring.remove_node("d")
        after = ring.assign(KEYS)
        for k in KEYS:
            if before[k] != "d":
                self.assertEqual(before[k], after[k])
            else:
                self.assertNotEqual(after[k], "d")

    def test_all_nodes_used(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], vnodes=50)
        self.assertEqual(set(ring.assign(KEYS).values()), {"a", "b", "c"})

    def test_single_node_single_vnode(self) -> None:
        ring = ConsistentHashRing(["only"], vnodes=1)
        self.assertEqual(ring.get_node("x"), "only")
        self.assertEqual(ring.vnodes, 1)

    def test_get_nodes_distinct(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], vnodes=10)
        got = ring.get_nodes("k", 3)
        self.assertEqual(sorted(got), ["a", "b", "c"])
        self.assertEqual(got[0], ring.get_node("k"))
        self.assertEqual(ring.get_nodes("k", 1), (got[0],))

    def test_errors(self) -> None:
        for bad in (0, -1, True, 1.5, "3"):
            with self.assertRaises(HashRingError):
                ConsistentHashRing(vnodes=bad)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            ConsistentHashRing("abc")
        ring = ConsistentHashRing(["a"], vnodes=2)
        for bad_name in ("", None, 5):
            with self.assertRaises(HashRingError):
                ring.add_node(bad_name)  # type: ignore[arg-type]
            with self.assertRaises(HashRingError):
                ring.get_node(bad_name)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            ring.add_node("a")
        with self.assertRaises(HashRingError):
            ring.remove_node("zzz")
        with self.assertRaises(HashRingError):
            ring.get_nodes("k", 2)
        with self.assertRaises(HashRingError):
            ring.get_nodes("k", 0)
        with self.assertRaises(HashRingError):
            ring.assign("abc")
        with self.assertRaises(HashRingError):
            hash_position(1)  # type: ignore[arg-type]

    def test_empty_ring(self) -> None:
        ring = ConsistentHashRing()
        with self.assertRaises(HashRingError):
            ring.get_node("k")
        ring.add_node("a")
        ring.remove_node("a")
        with self.assertRaises(HashRingError):
            ring.get_node("k")


if __name__ == "__main__":
    unittest.main()
