import dataclasses
import unittest

from repo_ready.d28b_hash_ring_178 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    EmptyRingError,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    hash_point,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashPoint(unittest.TestCase):
    def test_is_deterministic_64_bit(self) -> None:
        self.assertEqual(hash_point("abc"), hash_point("abc"))
        self.assertTrue(0 <= hash_point("abc") < 2**64)

    def test_known_value_is_stable(self) -> None:
        self.assertEqual(hash_point(""), int.from_bytes(bytes.fromhex("e3b0c44298fc1c14"), "big"))

    def test_different_values_differ(self) -> None:
        self.assertNotEqual(hash_point("a"), hash_point("b"))

    def test_rejects_non_str(self) -> None:
        for bad in (b"abc", 1, None, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                hash_point(bad)

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(HashRingError):
            hash_point("\ud800")


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = HashRing(("a",))
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(ring.nodes, ("a",))

    def test_nodes_are_sorted_so_order_does_not_matter(self) -> None:
        self.assertEqual(HashRing(["c", "a", "b"]), HashRing(("a", "b", "c")))
        self.assertEqual(HashRing(["c", "a", "b"]).nodes, ("a", "b", "c"))

    def test_list_input_is_accepted(self) -> None:
        self.assertEqual(HashRing(["a", "b"]).nodes, ("a", "b"))

    def test_empty_ring_is_allowed(self) -> None:
        self.assertEqual(HashRing(()).nodes, ())

    def test_vnode_bounds(self) -> None:
        self.assertEqual(HashRing(("a",), 1).vnodes, 1)
        self.assertEqual(HashRing(("a",), MAX_VNODES).vnodes, MAX_VNODES)

    def test_vnodes_zero_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(("a",), 0)

    def test_vnodes_too_large_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(("a",), MAX_VNODES + 1)

    def test_vnodes_wrong_type_rejected(self) -> None:
        for bad in (True, 1.0, "10", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                HashRing(("a",), bad)

    def test_nodes_wrong_container_rejected(self) -> None:
        for bad in ("abc", {"a"}, None, b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                HashRing(bad)

    def test_node_name_wrong_type_rejected(self) -> None:
        for bad in (1, None, ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                HashRing((bad,))

    def test_empty_node_name_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(("",))

    def test_duplicate_node_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(("a", "a"))

    def test_is_frozen(self) -> None:
        ring = HashRing(("a",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.nodes = ("b",)  # type: ignore[misc]

    def test_equal_rings_have_equal_placement(self) -> None:
        one = HashRing(("a", "b", "c"))
        two = HashRing(("c", "b", "a"))
        self.assertEqual([one.lookup(k) for k in KEYS], [two.lookup(k) for k in KEYS])


class TestLookup(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = HashRing(("alpha", "beta", "gamma"))

    def test_returns_a_member_node(self) -> None:
        for key in KEYS:
            self.assertIn(self.ring.lookup(key), ("alpha", "beta", "gamma"))

    def test_is_deterministic(self) -> None:
        again = HashRing(("gamma", "alpha", "beta"))
        for key in KEYS:
            self.assertEqual(self.ring.lookup(key), again.lookup(key))

    def test_empty_key_is_valid(self) -> None:
        self.assertIn(self.ring.lookup(""), ("alpha", "beta", "gamma"))

    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(("solo",))
        self.assertTrue(all(ring.lookup(k) == "solo" for k in KEYS))

    def test_all_nodes_receive_some_keys(self) -> None:
        owners = {self.ring.lookup(k) for k in KEYS}
        self.assertEqual(owners, {"alpha", "beta", "gamma"})

    def test_empty_ring_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            HashRing(()).lookup("x")

    def test_empty_ring_error_is_hash_ring_error(self) -> None:
        self.assertTrue(issubclass(EmptyRingError, HashRingError))

    def test_key_wrong_type_rejected(self) -> None:
        for bad in (None, 1, b"key", ["k"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.ring.lookup(bad)

    def test_wrap_around_maps_to_first_point(self) -> None:
        ring = HashRing(("a",), 1)
        # A single point: every position, including those past it, wraps to it.
        self.assertEqual(ring.lookup("anything"), "a")

    def test_adding_node_only_moves_keys_to_new_node(self) -> None:
        bigger = HashRing(("alpha", "beta", "gamma", "delta"))
        for key in KEYS:
            before = self.ring.lookup(key)
            after = bigger.lookup(key)
            if before != after:
                self.assertEqual(after, "delta")


class TestLookupN(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = HashRing(("a", "b", "c", "d"))

    def test_returns_distinct_nodes(self) -> None:
        for key in KEYS[:50]:
            result = self.ring.lookup_n(key, 3)
            self.assertEqual(len(result), 3)
            self.assertEqual(len(set(result)), 3)

    def test_first_is_primary_owner(self) -> None:
        for key in KEYS[:50]:
            self.assertEqual(self.ring.lookup_n(key, 2)[0], self.ring.lookup(key))

    def test_count_equal_to_node_count(self) -> None:
        self.assertEqual(set(self.ring.lookup_n("x", 4)), {"a", "b", "c", "d"})

    def test_count_zero_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            self.ring.lookup_n("x", 0)

    def test_count_too_large_rejected(self) -> None:
        with self.assertRaises(HashRingError):
            self.ring.lookup_n("x", 5)

    def test_count_wrong_type_rejected(self) -> None:
        for bad in (True, 1.0, "2", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.ring.lookup_n("x", bad)

    def test_key_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.ring.lookup_n(None, 1)

    def test_empty_ring_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            HashRing(()).lookup_n("x", 1)


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = HashRing(("a", "b"))
        diff = rebalance_diff(ring, HashRing(("b", "a")), KEYS)
        self.assertEqual(diff.moves, ())
        self.assertEqual(diff.moved, 0)
        self.assertEqual(diff.unchanged, len(KEYS))
        self.assertEqual(diff.total, len(KEYS))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_added_node_moves_only_to_new_node(self) -> None:
        old = HashRing(("a", "b", "c"))
        new = HashRing(("a", "b", "c", "d"))
        diff = rebalance_diff(old, new, KEYS)
        self.assertGreater(diff.moved, 0)
        for move in diff.moves:
            self.assertEqual(move.target, "d")
            self.assertEqual(move.source, old.lookup(move.key))
            self.assertNotEqual(move.source, move.target)

    def test_removed_node_moves_only_its_keys(self) -> None:
        old = HashRing(("a", "b", "c"))
        new = HashRing(("a", "b"))
        diff = rebalance_diff(old, new, KEYS)
        for move in diff.moves:
            self.assertEqual(move.source, "c")
            self.assertIn(move.target, ("a", "b"))

    def test_moves_keep_input_order(self) -> None:
        old = HashRing(("a", "b"))
        new = HashRing(("a", "b", "c"))
        diff = rebalance_diff(old, new, KEYS)
        positions = [KEYS.index(m.key) for m in diff.moves]
        self.assertEqual(positions, sorted(positions))

    def test_counts_are_consistent(self) -> None:
        diff = rebalance_diff(HashRing(("a",)), HashRing(("a", "b")), KEYS)
        self.assertEqual(diff.moved + diff.unchanged, diff.total)
        self.assertAlmostEqual(diff.moved_fraction, diff.moved / diff.total)

    def test_roughly_one_over_n_keys_move(self) -> None:
        keys = [f"k{i}" for i in range(4000)]
        diff = rebalance_diff(HashRing(("a", "b", "c", "d")), HashRing(("a", "b", "c", "d", "e")), keys)
        self.assertGreater(diff.moved_fraction, 0.1)
        self.assertLess(diff.moved_fraction, 0.35)

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(HashRing(("a",)), HashRing(("b",)), [])
        self.assertEqual(diff, RebalanceDiff(moves=(), total=0))
        self.assertEqual(diff.moved_fraction, 0.0)
        self.assertEqual(diff.unchanged, 0)

    def test_empty_keys_accepts_empty_rings(self) -> None:
        diff = rebalance_diff(HashRing(()), HashRing(()), ())
        self.assertEqual(diff.total, 0)

    def test_keys_on_empty_old_ring_raise(self) -> None:
        with self.assertRaises(EmptyRingError):
            rebalance_diff(HashRing(()), HashRing(("a",)), ["x"])

    def test_keys_on_empty_new_ring_raise(self) -> None:
        with self.assertRaises(EmptyRingError):
            rebalance_diff(HashRing(("a",)), HashRing(()), ["x"])

    def test_repeated_keys_counted_each_time(self) -> None:
        old = HashRing(("a",))
        new = HashRing(("a", "b"))
        moved_key = next(k for k in KEYS if new.lookup(k) != old.lookup(k))
        diff = rebalance_diff(old, new, [moved_key, moved_key])
        self.assertEqual(diff.total, 2)
        self.assertEqual(diff.moved, 2)

    def test_move_record_fields(self) -> None:
        move = KeyMove(key="k", source="a", target="b")
        self.assertEqual(move, KeyMove("k", "a", "b"))

    def test_old_must_be_ring(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(("a",), HashRing(("a",)), KEYS)  # type: ignore[arg-type]

    def test_new_must_be_ring(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(("a",)), None, KEYS)  # type: ignore[arg-type]

    def test_keys_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(("a",)), HashRing(("a",)), "key")

    def test_keys_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(("a",)), HashRing(("a",)), b"key")

    def test_keys_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(("a",)), HashRing(("a",)), 5)  # type: ignore[arg-type]

    def test_key_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(("a",)), HashRing(("a",)), ["ok", 3])


if __name__ == "__main__":
    unittest.main()
