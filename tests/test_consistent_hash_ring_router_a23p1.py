import unittest
from collections import Counter
from hashlib import sha256
from itertools import permutations
from unittest import mock

from repo_ready import consistent_hash_ring_router_a23p1 as router
from repo_ready.consistent_hash_ring_router_a23p1 import (
    DEFAULT_VIRTUAL_NODES,
    ConsistentHashRing,
    HashRingError,
)

NODES = ("alpha", "beta", "gamma", "delta")
KEYS = tuple(f"key-{index}" for index in range(2000))


def owners(ring: ConsistentHashRing) -> dict[str, str]:
    return {key: ring.get_node(key) for key in KEYS}


def reference_order(key: bytes, nodes: tuple[str, ...], vnodes: int) -> list[str]:
    """Brute-force preference order, independent of the implementation."""
    target = sha256(key).digest()
    points = sorted(
        (sha256(f"{index}:{node}".encode()).digest(), node)
        for node in nodes
        for index in range(vnodes)
    )
    clockwise = [p for p in points if p[0] >= target] + [
        p for p in points if p[0] < target
    ]
    return list(dict.fromkeys(node for _, node in clockwise))


class TestPlacement(unittest.TestCase):
    def test_matches_brute_force_reference(self) -> None:
        for vnodes in (1, 7):
            ring = ConsistentHashRing(NODES, virtual_nodes=vnodes)
            for key in KEYS[:200]:
                with self.subTest(vnodes=vnodes, key=key):
                    expected = reference_order(key.encode(), NODES, vnodes)
                    self.assertEqual(ring.get_node(key), expected[0])
                    self.assertEqual(
                        ring.get_nodes(key, len(NODES)), tuple(expected)
                    )

    def test_independent_of_insertion_order_and_history(self) -> None:
        expected = owners(ConsistentHashRing(NODES, virtual_nodes=20))
        for order in permutations(NODES):
            ring = ConsistentHashRing(order, virtual_nodes=20)
            self.assertEqual(owners(ring), expected)
        ring = ConsistentHashRing(NODES, virtual_nodes=20)
        ring.add_node("extra")
        ring.remove_node("extra")
        ring.remove_node("beta")
        ring.add_node("beta")
        self.assertEqual(owners(ring), expected)

    def test_key_on_a_point_belongs_to_that_point(self) -> None:
        ring = ConsistentHashRing(NODES, virtual_nodes=3)
        for node in NODES:
            for index in range(3):
                self.assertEqual(ring.get_node(f"{index}:{node}"), node)

    def test_key_after_last_point_wraps_to_first(self) -> None:
        ring = ConsistentHashRing(NODES, virtual_nodes=1)
        positions = {node: sha256(f"0:{node}".encode()).digest() for node in NODES}
        last = max(positions.values())
        key = next(k for k in KEYS if sha256(k.encode()).digest() > last)
        self.assertEqual(ring.get_node(key), min(positions, key=positions.__getitem__))

    def test_digest_ties_are_broken_by_node_name(self) -> None:
        with mock.patch.object(router, "_digest", return_value=b"same"):
            for order in (("a", "b"), ("b", "a")):
                ring = ConsistentHashRing(order, virtual_nodes=2)
                self.assertEqual(ring.get_nodes("k", 2), ("a", "b"))

    def test_str_and_utf8_bytes_keys_agree(self) -> None:
        ring = ConsistentHashRing(NODES)
        for key in ("", "plain", "ключ-é"):
            self.assertEqual(ring.get_node(key), ring.get_node(key.encode("utf-8")))


class TestKeyMovement(unittest.TestCase):
    def test_adding_a_node_only_moves_keys_to_it(self) -> None:
        ring = ConsistentHashRing(NODES)
        before = owners(ring)
        ring.add_node("epsilon")
        after = owners(ring)
        moved = [key for key in KEYS if before[key] != after[key]]
        self.assertEqual({after[key] for key in moved}, {"epsilon"})
        # Roughly 1/5 of keys, far from a modulo-style reshuffle.
        self.assertGreater(len(moved), len(KEYS) * 0.10)
        self.assertLess(len(moved), len(KEYS) * 0.30)

    def test_removing_a_node_only_moves_its_keys(self) -> None:
        ring = ConsistentHashRing(NODES)
        before = owners(ring)
        ring.remove_node("gamma")
        after = owners(ring)
        for key in KEYS:
            if before[key] == "gamma":
                self.assertNotEqual(after[key], "gamma")
            else:
                self.assertEqual(after[key], before[key])

    def test_removal_promotes_the_next_replica(self) -> None:
        ring = ConsistentHashRing(NODES, virtual_nodes=10)
        preferred = {key: ring.get_nodes(key, 2) for key in KEYS[:300]}
        ring.remove_node("alpha")
        for key, (first, second) in preferred.items():
            self.assertEqual(ring.get_node(key), second if first == "alpha" else first)


class TestDistribution(unittest.TestCase):
    def test_default_virtual_nodes_balance_load(self) -> None:
        counts = Counter(owners(ConsistentHashRing(NODES)).values())
        self.assertEqual(set(counts), set(NODES))
        for count in counts.values():
            self.assertGreater(count, len(KEYS) / len(NODES) * 0.7)
            self.assertLess(count, len(KEYS) / len(NODES) * 1.3)


class TestMembership(unittest.TestCase):
    def test_properties(self) -> None:
        ring = ConsistentHashRing(iter(["b", "a"]))
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(len(ring), 2)
        self.assertEqual(ring.virtual_nodes, DEFAULT_VIRTUAL_NODES)
        self.assertIn("a", ring)
        self.assertNotIn("c", ring)
        self.assertNotIn(["a"], ring)

    def test_single_node_owns_everything(self) -> None:
        ring = ConsistentHashRing(["only"], virtual_nodes=1)
        self.assertEqual(set(owners(ring).values()), {"only"})

    def test_empty_ring_lookups_fail(self) -> None:
        ring = ConsistentHashRing(["a"])
        ring.remove_node("a")
        for empty in (ring, ConsistentHashRing()):
            with self.assertRaises(HashRingError):
                empty.get_node("k")
            with self.assertRaises(HashRingError):
                empty.get_nodes("k", 1)

    def test_rejected_changes_leave_ring_unchanged(self) -> None:
        ring = ConsistentHashRing(NODES, virtual_nodes=5)
        before = owners(ring)
        for bad in ("alpha", "", None, 3, "\ud800"):
            with self.subTest(add=bad), self.assertRaises(HashRingError):
                ring.add_node(bad)  # type: ignore[arg-type]
        for bad in ("missing", None, ["alpha"]):
            with self.subTest(remove=bad), self.assertRaises(HashRingError):
                ring.remove_node(bad)  # type: ignore[arg-type]
        self.assertEqual(ring.nodes, tuple(sorted(NODES)))
        self.assertEqual(owners(ring), before)


class TestValidation(unittest.TestCase):
    def test_rejects_bad_virtual_nodes(self) -> None:
        for bad in (0, -1, 1.5, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                ConsistentHashRing(virtual_nodes=bad)  # type: ignore[arg-type]

    def test_rejects_bad_node_collections(self) -> None:
        for bad in ("abc", b"abc", ["a", "a"]):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                ConsistentHashRing(bad)  # type: ignore[arg-type]

    def test_rejects_bad_keys(self) -> None:
        ring = ConsistentHashRing(NODES)
        for bad in (None, 1, bytearray(b"k"), "\ud800"):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                ring.get_node(bad)  # type: ignore[arg-type]

    def test_rejects_bad_replica_count(self) -> None:
        ring = ConsistentHashRing(NODES)
        for bad in (0, -1, len(NODES) + 1, 1.0, True):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                ring.get_nodes("k", bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
