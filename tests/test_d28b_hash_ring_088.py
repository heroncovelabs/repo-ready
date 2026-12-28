import dataclasses
import unittest

from repo_ready.d28b_hash_ring_088 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    EmptyRingError,
    HashRing,
    KeyMove,
    RebalanceDiff,
    hash_position,
    rebalance_diff,
)

NODES = ("alpha", "beta", "gamma")
KEYS = tuple(f"key-{i:03d}" for i in range(200))


class TestHashPosition(unittest.TestCase):
    def test_is_deterministic_64_bit(self) -> None:
        self.assertEqual(hash_position("abc"), hash_position("abc"))
        self.assertTrue(0 <= hash_position("abc") < 2**64)

    def test_distinct_inputs_differ(self) -> None:
        self.assertNotEqual(hash_position("abc"), hash_position("abd"))

    def test_empty_string_is_hashable(self) -> None:
        self.assertIsInstance(hash_position(""), int)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            hash_position(b"abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            hash_position(None)  # type: ignore[arg-type]

    def test_rejects_unencodable_text(self) -> None:
        with self.assertRaises(ValueError):
            hash_position("\ud800")


class TestHashRingConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = HashRing(NODES)
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(len(ring), 3)

    def test_nodes_are_sorted_so_order_does_not_matter(self) -> None:
        self.assertEqual(HashRing(("gamma", "alpha", "beta")).nodes, NODES)
        self.assertEqual(HashRing(("gamma", "alpha", "beta")), HashRing(NODES))

    def test_empty_ring_is_allowed(self) -> None:
        ring = HashRing()
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.nodes, ())

    def test_is_frozen(self) -> None:
        ring = HashRing(NODES)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.vnodes = 5  # type: ignore[misc]

    def test_rejects_string_as_node_collection(self) -> None:
        with self.assertRaises(TypeError):
            HashRing("alpha")  # type: ignore[arg-type]

    def test_rejects_non_iterable_nodes(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(None)  # type: ignore[arg-type]

    def test_rejects_non_str_node(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(["alpha", ["beta"]])  # type: ignore[list-item]

    def test_rejects_empty_node_name(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(["alpha", ""])

    def test_rejects_hash_in_node_name(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(["a#b"])

    def test_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(["alpha", "alpha"])

    def test_rejects_bool_vnodes(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES, vnodes=True)

    def test_rejects_float_vnodes(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES, vnodes=2.0)  # type: ignore[arg-type]

    def test_rejects_zero_vnodes(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES, vnodes=0)

    def test_rejects_negative_vnodes(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES, vnodes=-1)

    def test_rejects_vnodes_above_maximum(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES, vnodes=MAX_VNODES + 1)

    def test_rejects_huge_vnodes_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES, vnodes=10**30)

    def test_accepts_boundary_vnodes(self) -> None:
        self.assertEqual(HashRing(("a",), vnodes=1).vnodes, 1)
        self.assertEqual(HashRing(("a",), vnodes=MAX_VNODES).vnodes, MAX_VNODES)


class TestNodeFor(unittest.TestCase):
    def test_placement_is_deterministic_across_instances(self) -> None:
        first = HashRing(NODES).assignments(KEYS)
        second = HashRing(reversed(NODES)).assignments(KEYS)
        self.assertEqual(first, second)

    def test_every_owner_is_a_member(self) -> None:
        ring = HashRing(NODES)
        self.assertTrue(set(ring.assignments(KEYS).values()) <= set(NODES))

    def test_all_nodes_receive_some_keys(self) -> None:
        owners = set(HashRing(NODES).assignments(KEYS).values())
        self.assertEqual(owners, set(NODES))

    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(["solo"])
        self.assertEqual(set(ring.assignments(KEYS).values()), {"solo"})

    def test_empty_ring_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            HashRing().node_for("key")

    def test_empty_ring_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EmptyRingError, ValueError))

    def test_wraparound_owner_is_first_point(self) -> None:
        ring = HashRing(NODES, vnodes=4)
        # A key hashing above every ring point wraps to the first point.
        top = ring._positions[-1]
        wrap_key = next(
            k for k in (f"probe-{i}" for i in range(100000)) if hash_position(k) > top
        )
        self.assertEqual(ring.node_for(wrap_key), ring._points[0][1])

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES).node_for(7)  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).node_for("")

    def test_rejects_unencodable_key(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).node_for("\udc80")


class TestAssignments(unittest.TestCase):
    def test_preserves_input_order(self) -> None:
        keys = ["zeta", "alpha", "mid"]
        self.assertEqual(list(HashRing(NODES).assignments(keys)), keys)

    def test_empty_keys_gives_empty_mapping(self) -> None:
        self.assertEqual(HashRing(NODES).assignments([]), {})

    def test_empty_ring_with_keys_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            HashRing().assignments(["a"])

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).assignments(["a", "a"])

    def test_rejects_string_as_keys(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES).assignments("abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable_keys(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES).assignments(None)  # type: ignore[arg-type]

    def test_rejects_nested_list_key_without_hashing_it(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES).assignments(["a", ["b"]])  # type: ignore[list-item]

    def test_rejects_empty_key_in_batch(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).assignments(["a", ""])


class TestMembershipChanges(unittest.TestCase):
    def test_with_node_adds_member(self) -> None:
        ring = HashRing(NODES).with_node("delta")
        self.assertEqual(ring.nodes, ("alpha", "beta", "delta", "gamma"))

    def test_with_node_rejects_existing(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).with_node("beta")

    def test_with_node_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            HashRing(NODES).with_node(1)  # type: ignore[arg-type]

    def test_without_node_removes_member(self) -> None:
        ring = HashRing(NODES).without_node("beta")
        self.assertEqual(ring.nodes, ("alpha", "gamma"))

    def test_without_unknown_node_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            HashRing(NODES).without_node("zeta")

    def test_without_node_rejects_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            HashRing(NODES).without_node("")

    def test_original_ring_is_unchanged(self) -> None:
        ring = HashRing(NODES)
        ring.with_node("delta")
        self.assertEqual(ring.nodes, NODES)


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_have_no_moves(self) -> None:
        diff = rebalance_diff(HashRing(NODES), HashRing(NODES), KEYS)
        self.assertEqual(diff.moves, ())
        self.assertEqual(diff.moved, 0)
        self.assertEqual(diff.total, len(KEYS))
        self.assertEqual(diff.fraction, 0.0)

    def test_adding_node_moves_only_to_new_node(self) -> None:
        old = HashRing(NODES)
        new = old.with_node("delta")
        diff = rebalance_diff(old, new, KEYS)
        self.assertGreater(diff.moved, 0)
        for move in diff.moves:
            self.assertEqual(move.target, "delta")
            self.assertNotEqual(move.source, "delta")

    def test_adding_node_moves_a_minority_of_keys(self) -> None:
        diff = rebalance_diff(HashRing(NODES), HashRing(NODES).with_node("delta"), KEYS)
        self.assertLess(diff.fraction, 0.5)

    def test_removing_node_moves_only_its_keys(self) -> None:
        old = HashRing(NODES)
        owners = old.assignments(KEYS)
        diff = rebalance_diff(old, old.without_node("beta"), KEYS)
        moved_keys = {m.key for m in diff.moves}
        self.assertEqual(moved_keys, {k for k, n in owners.items() if n == "beta"})
        for move in diff.moves:
            self.assertEqual(move.source, "beta")
            self.assertNotEqual(move.target, "beta")

    def test_moves_sorted_by_key(self) -> None:
        diff = rebalance_diff(HashRing(NODES), HashRing(NODES).with_node("delta"), KEYS)
        keys = [m.key for m in diff.moves]
        self.assertEqual(keys, sorted(keys))

    def test_diff_is_deterministic(self) -> None:
        old, new = HashRing(NODES), HashRing(NODES).with_node("delta")
        self.assertEqual(rebalance_diff(old, new, KEYS), rebalance_diff(old, new, KEYS))

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(HashRing(NODES), HashRing(NODES).with_node("d"), [])
        self.assertEqual(diff, RebalanceDiff(moves=(), total=0))
        self.assertEqual(diff.fraction, 0.0)

    def test_fraction_matches_counts(self) -> None:
        diff = rebalance_diff(HashRing(NODES), HashRing(NODES).with_node("d"), KEYS)
        self.assertAlmostEqual(diff.fraction, diff.moved / len(KEYS))

    def test_move_records_match_rings(self) -> None:
        old, new = HashRing(NODES), HashRing(NODES).with_node("delta")
        diff = rebalance_diff(old, new, KEYS)
        for move in diff.moves:
            self.assertIsInstance(move, KeyMove)
            self.assertEqual(move.source, old.node_for(move.key))
            self.assertEqual(move.target, new.node_for(move.key))

    def test_rejects_non_ring_old(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(list(NODES), HashRing(NODES), KEYS)  # type: ignore[arg-type]

    def test_rejects_non_ring_new(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(NODES), "alpha", KEYS)  # type: ignore[arg-type]

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(ValueError):
            rebalance_diff(HashRing(NODES), HashRing(NODES), ["a", "a"])

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(NODES), HashRing(NODES), [1])  # type: ignore[list-item]

    def test_rejects_non_iterable_keys(self) -> None:
        with self.assertRaises(TypeError):
            rebalance_diff(HashRing(NODES), HashRing(NODES), 5)  # type: ignore[arg-type]

    def test_empty_old_ring_raises(self) -> None:
        with self.assertRaises(EmptyRingError):
            rebalance_diff(HashRing(), HashRing(NODES), KEYS)


if __name__ == "__main__":
    unittest.main()
