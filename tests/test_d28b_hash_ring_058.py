import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_058 import (
    DEFAULT_REPLICAS,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    compute_rebalance,
    hash_position,
)

NODES = ["alpha", "beta", "gamma"]
KEYS = [f"key-{i:03d}" for i in range(200)]


class HashPositionTests(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"abc").digest()[:8], "big")
        self.assertEqual(hash_position("abc"), expected)

    def test_is_deterministic_and_64_bit(self) -> None:
        self.assertEqual(hash_position("x"), hash_position("x"))
        self.assertTrue(0 <= hash_position("x") < 2**64)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            hash_position(b"bytes")  # type: ignore[arg-type]

    def test_rejects_empty_and_blank(self) -> None:
        for value in ["", "   ", "\t\n"]:
            with self.subTest(value=value), self.assertRaises(HashRingError):
                hash_position(value)

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(HashRingError):
            hash_position("\ud800")


class ConstructionTests(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = HashRing()
        self.assertEqual(ring.replicas, DEFAULT_REPLICAS)
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.nodes, ())

    def test_nodes_are_sorted(self) -> None:
        ring = HashRing(["gamma", "alpha", "beta"])
        self.assertEqual(ring.nodes, ("alpha", "beta", "gamma"))
        self.assertEqual(len(ring), 3)

    def test_accepts_generator(self) -> None:
        ring = HashRing(n for n in NODES)
        self.assertEqual(ring.nodes, tuple(sorted(NODES)))

    def test_rejects_single_string_as_nodes(self) -> None:
        with self.assertRaises(TypeError):
            HashRing("alpha")

    def test_rejects_duplicate_nodes(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(["alpha", "alpha"])

    def test_rejects_bad_replicas(self) -> None:
        for value in [0, -1]:
            with self.subTest(value=value), self.assertRaises(HashRingError):
                HashRing(replicas=value)
        for value in [True, 1.5, "3", None]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                HashRing(replicas=value)  # type: ignore[arg-type]

    def test_rejects_invalid_node_names(self) -> None:
        with self.assertRaises(TypeError):
            HashRing([1])  # type: ignore[list-item]
        for value in ["", " "]:
            with self.subTest(value=value), self.assertRaises(HashRingError):
                HashRing([value])


class MembershipTests(unittest.TestCase):
    def test_add_and_remove(self) -> None:
        ring = HashRing(NODES, replicas=10)
        ring.add_node("delta")
        self.assertEqual(ring.nodes, ("alpha", "beta", "delta", "gamma"))
        ring.remove_node("beta")
        self.assertEqual(ring.nodes, ("alpha", "delta", "gamma"))

    def test_add_existing_raises(self) -> None:
        ring = HashRing(NODES)
        with self.assertRaises(HashRingError):
            ring.add_node("alpha")

    def test_remove_missing_raises(self) -> None:
        ring = HashRing(NODES)
        with self.assertRaises(HashRingError):
            ring.remove_node("zeta")

    def test_add_rejects_invalid_name(self) -> None:
        ring = HashRing()
        with self.assertRaises(TypeError):
            ring.add_node(None)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            ring.add_node("  ")
        with self.assertRaises(HashRingError):
            ring.remove_node("")

    def test_remove_then_readd_restores_placement(self) -> None:
        ring = HashRing(NODES)
        before = {k: ring.get_node(k) for k in KEYS}
        ring.remove_node("beta")
        ring.add_node("beta")
        after = {k: ring.get_node(k) for k in KEYS}
        self.assertEqual(before, after)

    def test_insertion_order_does_not_matter(self) -> None:
        a = HashRing(["alpha", "beta", "gamma"])
        b = HashRing(["gamma", "beta", "alpha"])
        self.assertEqual([a.get_node(k) for k in KEYS], [b.get_node(k) for k in KEYS])


class PlacementTests(unittest.TestCase):
    def test_empty_ring_raises(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing().get_node("anything")

    def test_single_node_owns_everything(self) -> None:
        ring = HashRing(["solo"], replicas=5)
        self.assertTrue(all(ring.get_node(k) == "solo" for k in KEYS))

    def test_placement_is_deterministic(self) -> None:
        first = HashRing(NODES)
        second = HashRing(NODES)
        self.assertEqual(
            [first.get_node(k) for k in KEYS], [second.get_node(k) for k in KEYS]
        )

    def test_results_are_known_nodes(self) -> None:
        ring = HashRing(NODES)
        self.assertTrue({ring.get_node(k) for k in KEYS} <= set(NODES))

    def test_all_nodes_receive_keys_with_virtual_nodes(self) -> None:
        ring = HashRing(NODES, replicas=100)
        owners = {ring.get_node(k) for k in KEYS}
        self.assertEqual(owners, set(NODES))

    def test_wraparound_key_goes_to_first_point(self) -> None:
        ring = HashRing(["alpha"], replicas=3)
        self.assertEqual(ring.get_node("anything-at-all"), "alpha")
        # A key hashed beyond the last point must wrap to index 0.
        ring._hashes = [0]  # white-box: force every key past the last point
        ring._points = [(0, "alpha")]
        self.assertEqual(ring.get_node("zzz"), "alpha")

    def test_get_node_rejects_invalid_key(self) -> None:
        ring = HashRing(NODES)
        with self.assertRaises(TypeError):
            ring.get_node(None)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            ring.get_node("")

    def test_removal_only_moves_keys_of_removed_node(self) -> None:
        ring = HashRing(NODES)
        before = {k: ring.get_node(k) for k in KEYS}
        ring.remove_node("gamma")
        for key, owner in before.items():
            if owner != "gamma":
                self.assertEqual(ring.get_node(key), owner)


class RebalanceTests(unittest.TestCase):
    def test_no_change_means_no_moves(self) -> None:
        ring = HashRing(NODES)
        diff = compute_rebalance(KEYS, ring, HashRing(NODES))
        self.assertEqual(diff.moves, ())
        self.assertEqual(diff.unchanged, len(KEYS))
        self.assertEqual(diff.total, len(KEYS))

    def test_adding_node_moves_only_to_new_node(self) -> None:
        before = HashRing(NODES)
        after = HashRing([*NODES, "delta"])
        diff = compute_rebalance(KEYS, before, after)
        self.assertGreater(len(diff.moves), 0)
        self.assertTrue(all(m.target == "delta" for m in diff.moves))
        self.assertTrue(all(m.source != "delta" for m in diff.moves))
        self.assertEqual(diff.total, len(KEYS))

    def test_removing_node_moves_only_its_keys(self) -> None:
        before = HashRing(NODES)
        after = HashRing(["alpha", "beta"])
        diff = compute_rebalance(KEYS, before, after)
        self.assertTrue(all(m.source == "gamma" for m in diff.moves))
        self.assertTrue(all(m.target != "gamma" for m in diff.moves))

    def test_moves_sorted_and_deduplicated(self) -> None:
        before = HashRing(NODES)
        after = HashRing([*NODES, "delta"])
        diff = compute_rebalance(reversed(KEYS + KEYS), before, after)
        keys = [m.key for m in diff.moves]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(diff.total, len(KEYS))

    def test_moves_match_direct_lookup(self) -> None:
        before = HashRing(NODES)
        after = HashRing(["alpha", "delta"])
        diff = compute_rebalance(KEYS, before, after)
        expected = [
            KeyMove(k, before.get_node(k), after.get_node(k))
            for k in sorted(KEYS)
            if before.get_node(k) != after.get_node(k)
        ]
        self.assertEqual(list(diff.moves), expected)

    def test_empty_keys_gives_empty_diff(self) -> None:
        diff = compute_rebalance([], HashRing(), HashRing())
        self.assertEqual(diff, RebalanceDiff(moves=(), unchanged=0))

    def test_empty_keys_with_empty_ring_is_fine(self) -> None:
        diff = compute_rebalance([], HashRing(), HashRing(NODES))
        self.assertEqual(diff.total, 0)

    def test_empty_ring_with_keys_raises(self) -> None:
        with self.assertRaises(HashRingError):
            compute_rebalance(KEYS, HashRing(), HashRing(NODES))
        with self.assertRaises(HashRingError):
            compute_rebalance(KEYS, HashRing(NODES), HashRing())

    def test_rejects_single_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            compute_rebalance("key", HashRing(NODES), HashRing(NODES))

    def test_rejects_invalid_key_items(self) -> None:
        with self.assertRaises(TypeError):
            compute_rebalance([1], HashRing(NODES), HashRing(NODES))  # type: ignore[list-item]
        with self.assertRaises(HashRingError):
            compute_rebalance([""], HashRing(NODES), HashRing(NODES))

    def test_rejects_non_ring_arguments(self) -> None:
        with self.assertRaises(TypeError):
            compute_rebalance(KEYS, NODES, HashRing(NODES))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_rebalance(KEYS, HashRing(NODES), None)  # type: ignore[arg-type]


class DataclassTests(unittest.TestCase):
    def test_key_move_is_frozen(self) -> None:
        move = KeyMove(key="k", source="a", target="b")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            move.target = "c"  # type: ignore[misc]

    def test_rebalance_diff_is_frozen(self) -> None:
        diff = RebalanceDiff(moves=(), unchanged=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.unchanged = 1  # type: ignore[misc]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(HashRingError, ValueError))


if __name__ == "__main__":
    unittest.main()
