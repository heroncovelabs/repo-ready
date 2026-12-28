import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_138 import (
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    hash_key,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashKey(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"abc").digest()[:8], "big")
        self.assertEqual(hash_key("abc"), expected)

    def test_is_64_bit_non_negative(self) -> None:
        for value in ("", "a", "x" * 1000, "\u00e9", "\U0001f600"):
            h = hash_key(value)
            self.assertGreaterEqual(h, 0)
            self.assertLess(h, 2**64)

    def test_empty_string_is_valid(self) -> None:
        self.assertIsInstance(hash_key(""), int)

    def test_lone_surrogate_is_hashed_not_rejected(self) -> None:
        self.assertIsInstance(hash_key("\ud800"), int)

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"abc", ["a"], 1.5):
            with self.subTest(value=bad), self.assertRaises(HashRingError):
                hash_key(bad)  # type: ignore[arg-type]


class TestConstruction(unittest.TestCase):
    def test_empty_ring(self) -> None:
        ring = HashRing()
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.nodes, ())
        self.assertEqual(ring.vnodes, 100)

    def test_nodes_sorted_regardless_of_input_order(self) -> None:
        self.assertEqual(HashRing(["c", "a", "b"]).nodes, ("a", "b", "c"))

    def test_placement_independent_of_input_order(self) -> None:
        a = HashRing(["n1", "n2", "n3"], vnodes=50)
        b = HashRing(["n3", "n1", "n2"], vnodes=50)
        self.assertEqual(
            [a.get_node(k) for k in KEYS], [b.get_node(k) for k in KEYS]
        )

    def test_vnodes_default_and_custom(self) -> None:
        self.assertEqual(HashRing(["a"], vnodes=7).vnodes, 7)

    def test_rejects_string_as_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing("abc")  # type: ignore[arg-type]

    def test_rejects_bytes_as_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(b"abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(5)  # type: ignore[arg-type]

    def test_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(["a", "a"])

    def test_rejects_non_str_node_element(self) -> None:
        for bad in (None, 1, ["a"], ("a",)):
            with self.subTest(node=bad), self.assertRaises(HashRingError):
                HashRing(["a", bad])  # type: ignore[list-item]

    def test_rejects_empty_node_name(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing([""])

    def test_rejects_bad_vnodes(self) -> None:
        for bad in (0, -1, 100_001, 1.0, "10", None, True):
            with self.subTest(vnodes=bad), self.assertRaises(HashRingError):
                HashRing(["a"], vnodes=bad)  # type: ignore[arg-type]

    def test_vnodes_boundaries_accepted(self) -> None:
        self.assertEqual(HashRing(["a"], vnodes=1).vnodes, 1)
        self.assertEqual(HashRing(["a"], vnodes=100_000).vnodes, 100_000)


class TestMembership(unittest.TestCase):
    def test_add_and_contains(self) -> None:
        ring = HashRing()
        ring.add_node("a")
        self.assertIn("a", ring)
        self.assertNotIn("b", ring)
        self.assertNotIn(1, ring)
        self.assertEqual(len(ring), 1)

    def test_add_duplicate_rejected(self) -> None:
        ring = HashRing(["a"])
        with self.assertRaises(HashRingError):
            ring.add_node("a")

    def test_add_invalid_rejected(self) -> None:
        ring = HashRing()
        with self.assertRaises(HashRingError):
            ring.add_node("")
        with self.assertRaises(HashRingError):
            ring.add_node(None)  # type: ignore[arg-type]

    def test_remove_node(self) -> None:
        ring = HashRing(["a", "b"])
        ring.remove_node("a")
        self.assertEqual(ring.nodes, ("b",))
        self.assertEqual({ring.get_node(k) for k in KEYS}, {"b"})

    def test_remove_unknown_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(["a"]).remove_node("b")

    def test_remove_then_readd_restores_placement(self) -> None:
        ring = HashRing(["a", "b", "c"])
        before = [ring.get_node(k) for k in KEYS]
        ring.remove_node("b")
        ring.add_node("b")
        self.assertEqual([ring.get_node(k) for k in KEYS], before)

    def test_repr(self) -> None:
        self.assertEqual(repr(HashRing(["b", "a"], vnodes=3)), "HashRing(nodes=['a', 'b'], vnodes=3)")


class TestLookup(unittest.TestCase):
    def test_get_node_on_empty_ring_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing().get_node("x")

    def test_get_node_single_node_owns_everything(self) -> None:
        ring = HashRing(["only"])
        self.assertEqual({ring.get_node(k) for k in KEYS}, {"only"})

    def test_get_node_returns_member(self) -> None:
        ring = HashRing(["a", "b", "c"])
        for key in KEYS:
            self.assertIn(ring.get_node(key), ("a", "b", "c"))

    def test_all_nodes_receive_keys(self) -> None:
        ring = HashRing(["a", "b", "c"])
        owners = {ring.get_node(k) for k in KEYS}
        self.assertEqual(owners, {"a", "b", "c"})

    def test_get_node_is_deterministic(self) -> None:
        ring = HashRing(["a", "b", "c"])
        self.assertEqual(ring.get_node("k"), ring.get_node("k"))

    def test_empty_key_is_valid(self) -> None:
        self.assertIn(HashRing(["a", "b"]).get_node(""), ("a", "b"))

    def test_matches_brute_force_clockwise_search(self) -> None:
        # Reference: scan every virtual point and pick the first one clockwise
        # from the key, wrapping to the smallest point when none is larger.
        nodes = ["a", "b", "c"]
        vnodes = 10
        ring = HashRing(nodes, vnodes=vnodes)
        points = sorted(
            (hash_key(f"{n}#{i}"), n) for n in nodes for i in range(vnodes)
        )
        for key in KEYS:
            position = hash_key(key)
            after = [p for p in points if p[0] >= position]
            expected = after[0][1] if after else points[0][1]
            self.assertEqual(ring.get_node(key), expected)

    def test_get_node_rejects_non_str_key(self) -> None:
        ring = HashRing(["a"])
        for bad in (None, 1, b"k", ["k"]):
            with self.subTest(key=bad), self.assertRaises(HashRingError):
                ring.get_node(bad)  # type: ignore[arg-type]


class TestGetNodes(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = HashRing(["a", "b", "c", "d"], vnodes=20)

    def test_first_is_owner(self) -> None:
        for key in KEYS[:50]:
            self.assertEqual(self.ring.get_nodes(key, 3)[0], self.ring.get_node(key))

    def test_returns_distinct_nodes(self) -> None:
        for key in KEYS[:50]:
            nodes = self.ring.get_nodes(key, 4)
            self.assertEqual(len(nodes), 4)
            self.assertEqual(len(set(nodes)), 4)

    def test_count_one(self) -> None:
        self.assertEqual(len(self.ring.get_nodes("x", 1)), 1)

    def test_count_equal_to_node_count(self) -> None:
        self.assertEqual(sorted(self.ring.get_nodes("x", 4)), ["a", "b", "c", "d"])

    def test_count_out_of_range_rejected(self) -> None:
        for bad in (0, -1, 5):
            with self.subTest(count=bad), self.assertRaises(HashRingError):
                self.ring.get_nodes("x", bad)

    def test_count_wrong_type_rejected(self) -> None:
        for bad in (1.0, "2", None, True):
            with self.subTest(count=bad), self.assertRaises(HashRingError):
                self.ring.get_nodes("x", bad)  # type: ignore[arg-type]

    def test_empty_ring_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing().get_nodes("x", 1)

    def test_key_type_checked(self) -> None:
        with self.assertRaises(HashRingError):
            self.ring.get_nodes(None, 1)  # type: ignore[arg-type]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = HashRing(["a", "b", "c"])
        diff = rebalance_diff(ring, HashRing(["c", "b", "a"]), KEYS)
        self.assertEqual(diff.moves, ())
        self.assertEqual(diff.stayed, len(KEYS))
        self.assertEqual(diff.total, len(KEYS))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_moves_only_to_new_node(self) -> None:
        old = HashRing(["a", "b", "c"])
        new = HashRing(["a", "b", "c", "d"])
        diff = rebalance_diff(old, new, KEYS)
        self.assertGreater(diff.moved, 0)
        for move in diff.moves:
            self.assertEqual(move.target, "d")
            self.assertNotEqual(move.source, "d")
        self.assertEqual(diff.moved + diff.stayed, len(KEYS))

    def test_removing_node_moves_only_its_keys(self) -> None:
        old = HashRing(["a", "b", "c"])
        new = HashRing(["a", "b"])
        diff = rebalance_diff(old, new, KEYS)
        for move in diff.moves:
            self.assertEqual(move.source, "c")
            self.assertIn(move.target, ("a", "b"))
        owned_by_c = sum(1 for k in KEYS if old.get_node(k) == "c")
        self.assertEqual(diff.moved, owned_by_c)

    def test_moves_sorted_by_key(self) -> None:
        diff = rebalance_diff(HashRing(["a"]), HashRing(["a", "b"]), KEYS)
        keys = [m.key for m in diff.moves]
        self.assertEqual(keys, sorted(keys))

    def test_moves_record_source_and_target(self) -> None:
        old = HashRing(["a"])
        new = HashRing(["b"])
        diff = rebalance_diff(old, new, ["x", "y"])
        self.assertEqual(
            diff.moves,
            (KeyMove("x", "a", "b"), KeyMove("y", "a", "b")),
        )
        self.assertEqual(diff.stayed, 0)
        self.assertEqual(diff.moved_fraction, 1.0)

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(HashRing(["a"]), HashRing(["b"]), [])
        self.assertEqual(diff, RebalanceDiff(moves=(), stayed=0, total=0))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_empty_keys_allow_empty_rings(self) -> None:
        diff = rebalance_diff(HashRing(), HashRing(), [])
        self.assertEqual(diff.total, 0)

    def test_empty_ring_with_keys_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(), HashRing(["a"]), ["k"])
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(["a"]), HashRing(), ["k"])

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(["a"]), HashRing(["a"]), ["k", "k"])

    def test_bare_string_keys_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(["a"]), HashRing(["a"]), "abc")  # type: ignore[arg-type]

    def test_non_iterable_keys_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(["a"]), HashRing(["a"]), 3)  # type: ignore[arg-type]

    def test_non_str_key_element_rejected(self) -> None:
        for bad in (None, 1, ["k"]):
            with self.subTest(key=bad), self.assertRaises(HashRingError):
                rebalance_diff(HashRing(["a"]), HashRing(["a"]), ["ok", bad])  # type: ignore[list-item]

    def test_non_ring_arguments_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            rebalance_diff(None, HashRing(["a"]), ["k"])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(["a"]), ["a"], ["k"])  # type: ignore[arg-type]

    def test_moved_fraction_reasonable_for_added_node(self) -> None:
        # Consistent hashing: adding one of five nodes should move roughly 1/5.
        diff = rebalance_diff(
            HashRing(["a", "b", "c", "d"]), HashRing(["a", "b", "c", "d", "e"]), KEYS
        )
        self.assertGreater(diff.moved_fraction, 0.05)
        self.assertLess(diff.moved_fraction, 0.45)

    def test_results_are_frozen(self) -> None:
        diff = rebalance_diff(HashRing(["a"]), HashRing(["b"]), ["x"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.stayed = 9  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.moves[0].target = "z"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
