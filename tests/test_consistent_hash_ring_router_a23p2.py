import bisect
import unittest
from collections import Counter

from repo_ready.consistent_hash_ring_router_a23p2 import (
    DEFAULT_VIRTUAL_NODES,
    ConsistentHashRing,
    HashRingError,
    hash_key,
    moved_keys,
)

KEYS = [f"user:{index}" for index in range(2000)]


def reference_owner(nodes: list[str], virtual_nodes: int, key: str) -> str:
    points = sorted(
        (hash_key(f"{node}#{index}"), node)
        for node in nodes
        for index in range(virtual_nodes)
    )
    position = hash_key(key)
    index = bisect.bisect_left([point for point, _ in points], position)
    return points[index % len(points)][1]


class TestHashKey(unittest.TestCase):
    def test_uses_first_eight_bytes_of_sha256(self) -> None:
        self.assertEqual(hash_key(""), 0xE3B0C44298FC1C14)
        self.assertEqual(hash_key("abc"), 0xBA7816BF8F01CFEA)

    def test_is_deterministic_and_64_bit(self) -> None:
        self.assertEqual(hash_key("node-a#0"), hash_key("node-a#0"))
        for key in KEYS[:100]:
            self.assertTrue(0 <= hash_key(key) < 2**64)

    def test_encodes_unicode_as_utf8(self) -> None:
        self.assertNotEqual(hash_key("café"), hash_key("cafe"))

    def test_rejects_non_string(self) -> None:
        for value in (b"abc", 1, None):
            with self.subTest(value=value):
                with self.assertRaises(HashRingError):
                    hash_key(value)  # type: ignore[arg-type]


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = ConsistentHashRing()
        self.assertEqual(ring.virtual_nodes, DEFAULT_VIRTUAL_NODES)
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.nodes, ())

    def test_initial_nodes_are_sorted_and_contained(self) -> None:
        ring = ConsistentHashRing(["b", "c", "a"], virtual_nodes=5)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(len(ring), 3)
        self.assertIn("a", ring)
        self.assertNotIn("d", ring)

    def test_hash_ring_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(HashRingError, ValueError))

    def test_rejects_invalid_virtual_nodes(self) -> None:
        for value in (0, -1, True, 1.5, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(HashRingError):
                    ConsistentHashRing(virtual_nodes=value)  # type: ignore[arg-type]

    def test_rejects_duplicate_initial_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            ConsistentHashRing(["a", "a"])


class TestNodeManagement(unittest.TestCase):
    def test_add_and_remove(self) -> None:
        ring = ConsistentHashRing(virtual_nodes=3)
        ring.add_node("a")
        ring.add_node("b")
        self.assertEqual(ring.nodes, ("a", "b"))
        ring.remove_node("a")
        self.assertEqual(ring.nodes, ("b",))
        self.assertEqual({ring.get_node(key) for key in KEYS[:50]}, {"b"})

    def test_rejects_invalid_node_names(self) -> None:
        ring = ConsistentHashRing()
        for node in ("", "   ", 1, None):
            with self.subTest(node=node):
                with self.assertRaises(HashRingError):
                    ring.add_node(node)  # type: ignore[arg-type]
                with self.assertRaises(HashRingError):
                    ring.remove_node(node)  # type: ignore[arg-type]

    def test_rejects_duplicate_add(self) -> None:
        ring = ConsistentHashRing(["a"])
        with self.assertRaisesRegex(HashRingError, "already"):
            ring.add_node("a")
        self.assertEqual(ring.nodes, ("a",))

    def test_rejects_removing_unknown_node(self) -> None:
        ring = ConsistentHashRing(["a"])
        with self.assertRaisesRegex(HashRingError, "not on the ring"):
            ring.remove_node("b")

    def test_remove_then_readd_restores_routing(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], virtual_nodes=20)
        before = ring.assign(KEYS)
        ring.remove_node("b")
        ring.add_node("b")
        self.assertEqual(ring.assign(KEYS), before)


class TestRouting(unittest.TestCase):
    def test_known_assignments_are_stable(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], virtual_nodes=10)
        self.assertEqual(
            [ring.get_node(key) for key in ("user:1", "user:2", "user:3", "user:4")],
            ["c", "a", "a", "a"],
        )
        self.assertEqual(ring.get_nodes("user:1", 3), ("c", "a", "b"))

    def test_matches_reference_implementation_including_wraparound(self) -> None:
        nodes = ["alpha", "beta", "gamma"]
        ring = ConsistentHashRing(nodes, virtual_nodes=2)
        top = max(hash_key(f"{node}#{index}") for node in nodes for index in range(2))
        wrapped = [key for key in KEYS if hash_key(key) > top]
        self.assertTrue(wrapped, "expected some keys to hash past the last point")
        for key in KEYS:
            self.assertEqual(ring.get_node(key), reference_owner(nodes, 2, key))

    def test_key_on_exact_point_routes_to_that_node(self) -> None:
        ring = ConsistentHashRing(["a", "b"], virtual_nodes=4)
        self.assertEqual(ring.get_node("b#2"), "b")
        self.assertEqual(ring.get_node("a#0"), "a")

    def test_independent_of_insertion_order(self) -> None:
        first = ConsistentHashRing(["a", "b", "c", "d"], virtual_nodes=16)
        second = ConsistentHashRing(["d", "b", "a", "c"], virtual_nodes=16)
        self.assertEqual(first.assign(KEYS), second.assign(KEYS))

    def test_single_node_owns_everything(self) -> None:
        ring = ConsistentHashRing(["only"], virtual_nodes=1)
        self.assertEqual(set(ring.assign(KEYS).values()), {"only"})

    def test_empty_key_is_routable(self) -> None:
        ring = ConsistentHashRing(["a", "b"])
        self.assertIn(ring.get_node(""), ("a", "b"))

    def test_virtual_nodes_balance_load(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c", "d"], virtual_nodes=200)
        counts = Counter(ring.assign(KEYS).values())
        self.assertEqual(set(counts), {"a", "b", "c", "d"})
        for node, count in counts.items():
            with self.subTest(node=node):
                self.assertGreater(count, len(KEYS) / 4 * 0.75)
                self.assertLess(count, len(KEYS) / 4 * 1.25)

    def test_empty_ring_raises(self) -> None:
        ring = ConsistentHashRing()
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            ring.get_node("k")
        with self.assertRaises(HashRingError):
            ring.assign(["k"])

    def test_rejects_non_string_key(self) -> None:
        ring = ConsistentHashRing(["a"])
        with self.assertRaises(HashRingError):
            ring.get_node(42)  # type: ignore[arg-type]

    def test_assign_empty_keys(self) -> None:
        self.assertEqual(ConsistentHashRing(["a"]).assign([]), {})


class TestGetNodes(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = ConsistentHashRing(["a", "b", "c", "d"], virtual_nodes=8)

    def test_first_entry_is_owner_and_entries_are_distinct(self) -> None:
        for key in KEYS[:200]:
            replicas = self.ring.get_nodes(key, 3)
            self.assertEqual(replicas[0], self.ring.get_node(key))
            self.assertEqual(len(set(replicas)), 3)

    def test_all_nodes(self) -> None:
        self.assertEqual(sorted(self.ring.get_nodes("k", 4)), ["a", "b", "c", "d"])

    def test_shorter_prefix_is_consistent(self) -> None:
        for key in KEYS[:50]:
            self.assertEqual(self.ring.get_nodes(key, 2), self.ring.get_nodes(key, 4)[:2])

    def test_rejects_invalid_count(self) -> None:
        for count in (0, -1, True, 2.0, "2"):
            with self.subTest(count=count):
                with self.assertRaises(HashRingError):
                    self.ring.get_nodes("k", count)  # type: ignore[arg-type]

    def test_rejects_count_above_node_count(self) -> None:
        with self.assertRaisesRegex(HashRingError, "exceeds"):
            self.ring.get_nodes("k", 5)


class TestMinimalMovement(unittest.TestCase):
    def test_adding_node_only_moves_keys_to_new_node(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], virtual_nodes=50)
        before = ring.assign(KEYS)
        ring.add_node("d")
        after = ring.assign(KEYS)
        moved = moved_keys(before, after)
        self.assertTrue(moved)
        self.assertTrue(all(after[key] == "d" for key in moved))
        self.assertEqual(set(moved), {k for k, node in after.items() if node == "d"})
        self.assertLess(len(moved), len(KEYS) * 0.4)

    def test_removing_node_only_moves_its_keys(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c", "d"], virtual_nodes=50)
        before = ring.assign(KEYS)
        ring.remove_node("b")
        after = ring.assign(KEYS)
        moved = moved_keys(before, after)
        self.assertEqual(set(moved), {k for k, node in before.items() if node == "b"})
        self.assertNotIn("b", after.values())


class TestMovedKeys(unittest.TestCase):
    def test_reports_sorted_differences(self) -> None:
        before = {"z": "a", "m": "a", "k": "b"}
        after = {"z": "b", "m": "a", "k": "a"}
        self.assertEqual(moved_keys(before, after), ("k", "z"))

    def test_identical_and_empty(self) -> None:
        self.assertEqual(moved_keys({"k": "a"}, {"k": "a"}), ())
        self.assertEqual(moved_keys({}, {}), ())

    def test_rejects_mismatched_keys(self) -> None:
        with self.assertRaisesRegex(HashRingError, "same keys"):
            moved_keys({"k": "a"}, {"j": "a"})


if __name__ == "__main__":
    unittest.main()
