import unittest
from collections import Counter

from repo_ready.consistent_hash_ring_router_s23p1 import (
    DEFAULT_VNODES,
    EmptyRingError,
    HashRing,
    HashRingError,
    moved_keys,
    ring_position,
)

KEYS = [f"key-{i}" for i in range(2000)]


class TestRingPosition(unittest.TestCase):
    def test_known_sha256_prefix(self) -> None:
        # SHA-256 of the empty input starts with e3b0c44298fc1c14.
        self.assertEqual(ring_position(""), 0xE3B0C44298FC1C14)
        self.assertEqual(ring_position(b""), 0xE3B0C44298FC1C14)

    def test_str_and_utf8_bytes_agree(self) -> None:
        self.assertEqual(ring_position("café"), ring_position("café".encode()))

    def test_range_is_64_bit(self) -> None:
        for key in KEYS[:100]:
            self.assertTrue(0 <= ring_position(key) < 2**64)

    def test_rejects_non_string_keys(self) -> None:
        for bad in (1, None, 1.5, ["a"], bytearray(b"a")):
            with self.assertRaises(TypeError):
                ring_position(bad)  # type: ignore[arg-type]


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = HashRing()
        self.assertEqual(ring.default_vnodes, DEFAULT_VNODES)
        self.assertEqual(ring.nodes, ())
        self.assertEqual(len(ring), 0)

    def test_nodes_sorted_and_counted(self) -> None:
        ring = HashRing(["c", "a", "b"], vnodes=10)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(len(ring), 3)
        self.assertIn("a", ring)
        self.assertNotIn("z", ring)
        self.assertEqual(ring.vnodes_for("a"), 10)

    def test_invalid_vnodes(self) -> None:
        for bad in (0, -1, True, 1.0, "10", None):
            with self.assertRaises(HashRingError):
                HashRing(vnodes=bad)  # type: ignore[arg-type]

    def test_duplicate_nodes_in_constructor(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(["a", "a"])

    def test_error_types_are_standard(self) -> None:
        self.assertTrue(issubclass(HashRingError, ValueError))
        self.assertTrue(issubclass(EmptyRingError, LookupError))


class TestMembership(unittest.TestCase):
    def test_add_node_with_custom_vnodes(self) -> None:
        ring = HashRing(vnodes=5)
        ring.add_node("a")
        ring.add_node("b", vnodes=50)
        self.assertEqual(ring.vnodes_for("a"), 5)
        self.assertEqual(ring.vnodes_for("b"), 50)

    def test_add_invalid_node(self) -> None:
        ring = HashRing()
        for bad in ("", "   ", 3, None):
            with self.assertRaises(HashRingError):
                ring.add_node(bad)  # type: ignore[arg-type]

    def test_add_invalid_vnodes(self) -> None:
        ring = HashRing()
        for bad in (0, -5, False, 2.5):
            with self.assertRaises(HashRingError):
                ring.add_node("a", vnodes=bad)  # type: ignore[arg-type]
        self.assertEqual(ring.nodes, ())

    def test_add_duplicate_node(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(HashRingError):
            ring.add_node("a")
        self.assertEqual(ring.vnodes_for("a"), DEFAULT_VNODES)

    def test_remove_node(self) -> None:
        ring = HashRing(["a", "b"], vnodes=10)
        ring.remove_node("a")
        self.assertEqual(ring.nodes, ("b",))
        self.assertTrue(all(node == "b" for node in ring.assign(KEYS[:200]).values()))

    def test_remove_unknown_node(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(KeyError):
            ring.remove_node("b")

    def test_vnodes_for_unknown_node(self) -> None:
        with self.assertRaises(KeyError):
            HashRing().vnodes_for("a")


class TestRouting(unittest.TestCase):
    def test_empty_ring_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            HashRing().get_node("k")

    def test_empty_ring_after_removal_raises(self) -> None:
        ring = HashRing(["a"])
        ring.remove_node("a")
        with self.assertRaises(EmptyRingError):
            ring.get_node("k")

    def test_invalid_key_type(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(TypeError):
            ring.get_node(42)  # type: ignore[arg-type]

    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(["only"], vnodes=1)
        self.assertEqual(set(ring.assign(KEYS).values()), {"only"})

    def test_routes_to_next_point_clockwise_with_wraparound(self) -> None:
        ring = HashRing(["a", "b"], vnodes=1)
        pos_a = ring_position("a#0")
        pos_b = ring_position("b#0")
        low, high = sorted([(pos_a, "a"), (pos_b, "b")])
        for key in KEYS[:300]:
            position = ring_position(key)
            expected = high[1] if low[0] < position <= high[0] else low[1]
            self.assertEqual(ring.get_node(key), expected)

    def test_deterministic_across_instances_and_insertion_order(self) -> None:
        first = HashRing(["a", "b", "c"], vnodes=20)
        second = HashRing(["c", "a", "b"], vnodes=20)
        self.assertEqual(first.assign(KEYS), second.assign(KEYS))
        self.assertEqual(first.get_node("key-0"), first.get_node(b"key-0"))

    def test_assign_preserves_order(self) -> None:
        ring = HashRing(["a", "b"])
        keys = ["z", "y", "x"]
        self.assertEqual(list(ring.assign(keys)), keys)
        self.assertEqual(ring.assign([]), {})

    def test_all_nodes_receive_keys_with_reasonable_balance(self) -> None:
        nodes = ["n1", "n2", "n3", "n4"]
        counts = Counter(HashRing(nodes, vnodes=200).assign(KEYS).values())
        self.assertEqual(set(counts), set(nodes))
        expected = len(KEYS) / len(nodes)
        for count in counts.values():
            self.assertGreater(count, expected * 0.7)
            self.assertLess(count, expected * 1.3)

    def test_more_vnodes_gives_larger_share(self) -> None:
        ring = HashRing(vnodes=20)
        ring.add_node("small")
        ring.add_node("big", vnodes=200)
        counts = Counter(ring.assign(KEYS).values())
        self.assertGreater(counts["big"], counts["small"] * 3)


class TestMinimalMovement(unittest.TestCase):
    def test_adding_node_only_moves_keys_to_new_node(self) -> None:
        ring = HashRing(["a", "b", "c"], vnodes=50)
        before = ring.assign(KEYS)
        ring.add_node("d")
        after = ring.assign(KEYS)
        moved = moved_keys(before, after)
        self.assertTrue(moved)
        self.assertTrue(all(after[key] == "d" for key in moved))
        self.assertEqual(len(moved), list(after.values()).count("d"))
        # Roughly 1/4 of keys should move to the fourth node.
        self.assertLess(len(moved), len(KEYS) * 0.4)

    def test_removing_node_only_moves_its_keys(self) -> None:
        ring = HashRing(["a", "b", "c", "d"], vnodes=50)
        before = ring.assign(KEYS)
        ring.remove_node("b")
        after = ring.assign(KEYS)
        moved = moved_keys(before, after)
        self.assertEqual(moved, [key for key, node in before.items() if node == "b"])
        self.assertNotIn("b", after.values())

    def test_add_then_remove_restores_assignment(self) -> None:
        ring = HashRing(["a", "b", "c"], vnodes=30)
        before = ring.assign(KEYS)
        ring.add_node("d", vnodes=70)
        ring.remove_node("d")
        self.assertEqual(ring.assign(KEYS), before)


class TestMovedKeys(unittest.TestCase):
    def test_reports_changed_keys_in_before_order(self) -> None:
        before = {"k1": "a", "k2": "b", "k3": "a"}
        after = {"k3": "b", "k1": "a", "k2": "c"}
        self.assertEqual(moved_keys(before, after), ["k2", "k3"])

    def test_ignores_keys_missing_from_after(self) -> None:
        self.assertEqual(moved_keys({"k1": "a"}, {}), [])
        self.assertEqual(moved_keys({}, {"k1": "a"}), [])


if __name__ == "__main__":
    unittest.main()
