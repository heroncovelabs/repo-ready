import dataclasses
import unittest

from repo_ready.d28b_hash_ring_038 import (
    MAX_REPLICAS,
    RING_SIZE,
    HashRing,
    HashRingError,
    KeyMove,
    RebalanceDiff,
    VirtualNode,
    build_ring,
    hash_position,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashPosition(unittest.TestCase):
    def test_known_value_is_stable(self) -> None:
        # First 8 bytes of sha256(b"") interpreted big-endian.
        self.assertEqual(hash_position(""), 0xE3B0C44298FC1C14)

    def test_range(self) -> None:
        for key in KEYS[:50]:
            self.assertTrue(0 <= hash_position(key) < RING_SIZE)


class TestBuildRing(unittest.TestCase):
    def test_vnode_count_and_sorting(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=10)
        self.assertEqual(len(ring.vnodes), 30)
        self.assertEqual(list(ring.vnodes), sorted(ring.vnodes))
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.replicas, 10)

    def test_vnode_positions_derive_from_name_and_replica(self) -> None:
        ring = build_ring(["solo"], replicas=2)
        expected = sorted(VirtualNode(hash_position(f"solo#{r}"), "solo", r) for r in range(2))
        self.assertEqual(ring.vnodes, tuple(expected))

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["c", "a", "b"]), build_ring(["a", "b", "c"]))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(build_ring(iter(("a", "b"))), build_ring(("b", "a")))

    def test_replica_bounds(self) -> None:
        self.assertEqual(len(build_ring(["a"], replicas=1).vnodes), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)

    def test_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual((ring.vnodes, ring.nodes), ((), ()))
        with self.assertRaisesRegex(HashRingError, "ring has no nodes"):
            ring.locate("k")
        self.assertEqual(ring.place([]), {})

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.replicas = 3  # type: ignore[misc]


class TestBuildRingErrors(unittest.TestCase):
    def assert_invalid(self, message: str, *args: object, **kwargs: object) -> None:
        with self.assertRaisesRegex(HashRingError, message) as ctx:
            build_ring(*args, **kwargs)  # type: ignore[arg-type]
        self.assertIsInstance(ctx.exception, ValueError)

    def test_replicas_type(self) -> None:
        for bad in (True, 2.0, "3", None):
            self.assert_invalid("replicas must be an int", ["a"], replicas=bad)

    def test_replicas_range(self) -> None:
        for bad in (0, -1, MAX_REPLICAS + 1):
            self.assert_invalid("replicas must be between", ["a"], replicas=bad)

    def test_nodes_string(self) -> None:
        self.assert_invalid("not a string", "abc")

    def test_malformed_node_names(self) -> None:
        for bad in ([""], ["   "], [None], [1], ["a", b"b"]):
            self.assert_invalid("non-empty strings", bad)

    def test_duplicate_nodes(self) -> None:
        self.assert_invalid("unique", ["a", "b", "a"])


class TestLocateAndPlace(unittest.TestCase):
    def setUp(self) -> None:
        self.ring = build_ring(["alpha", "beta", "gamma"], replicas=50)

    def test_locate_is_deterministic(self) -> None:
        other = build_ring(["gamma", "alpha", "beta"], replicas=50)
        for key in KEYS:
            self.assertEqual(self.ring.locate(key), other.locate(key))

    def test_locate_matches_clockwise_successor(self) -> None:
        for key in KEYS[:100]:
            position = hash_position(key)
            successor = next((v for v in self.ring.vnodes if v.position >= position), self.ring.vnodes[0])
            self.assertEqual(self.ring.locate(key), successor.node)

    def test_exact_position_and_wraparound(self) -> None:
        ring = HashRing(
            (VirtualNode(10, "low", 0), VirtualNode(RING_SIZE - 10, "high", 0)),
            replicas=1,
        )
        cases = {
            0: "low",
            10: "low",
            11: "high",
            RING_SIZE - 10: "high",
            RING_SIZE - 9: "low",
            RING_SIZE - 1: "low",
        }
        for position, owner in cases.items():
            self.assertEqual(ring.owner_at(position), owner, position)

    def test_owner_at_invalid_position(self) -> None:
        for bad in (-1, RING_SIZE):
            with self.assertRaisesRegex(HashRingError, "position must be in"):
                self.ring.owner_at(bad)
        for bad in (True, 1.0, "1", None):
            with self.assertRaisesRegex(HashRingError, "position must be an int"):
                self.ring.owner_at(bad)  # type: ignore[arg-type]

    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], replicas=1)
        self.assertEqual(set(ring.place(KEYS).values()), {"only"})

    def test_every_node_receives_keys(self) -> None:
        owners = self.ring.place(KEYS).values()
        self.assertEqual(set(owners), {"alpha", "beta", "gamma"})

    def test_place_sorted_and_deduplicated(self) -> None:
        placed = self.ring.place(["b", "a", "b", ""])
        self.assertEqual(list(placed), ["", "a", "b"])
        self.assertEqual(placed["a"], self.ring.locate("a"))

    def test_place_empty(self) -> None:
        self.assertEqual(self.ring.place([]), {})

    def test_invalid_keys(self) -> None:
        for bad in (None, 1, b"k"):
            with self.assertRaisesRegex(HashRingError, "keys must be strings"):
                self.ring.locate(bad)  # type: ignore[arg-type]
            with self.assertRaisesRegex(HashRingError, "keys must be strings"):
                self.ring.place(["ok", bad])  # type: ignore[list-item]
        with self.assertRaisesRegex(HashRingError, "not a string"):
            self.ring.place("abc")


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings(self) -> None:
        ring = build_ring(["a", "b"])
        diff = rebalance_diff(ring, build_ring(["b", "a"]), KEYS)
        self.assertEqual(diff, RebalanceDiff((), (), (), len(KEYS)))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertEqual((diff.added_nodes, diff.removed_nodes), (("d",), ()))
        self.assertTrue(diff.moves)
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertLess(diff.moved_fraction, 0.5)

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "c"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertEqual((diff.added_nodes, diff.removed_nodes), ((), ("b",)))
        owned_by_b = [k for k, owner in before.place(KEYS).items() if owner == "b"]
        self.assertEqual([move.key for move in diff.moves], owned_by_b)
        self.assertTrue(all(move.source == "b" for move in diff.moves))

    def test_moves_sorted_and_consistent(self) -> None:
        before = build_ring(["a", "b"])
        after = build_ring(["b", "c"])
        diff = rebalance_diff(before, after, reversed(KEYS))
        self.assertEqual([m.key for m in diff.moves], sorted(m.key for m in diff.moves))
        for move in diff.moves:
            self.assertEqual(move, KeyMove(move.key, before.locate(move.key), after.locate(move.key)))
        self.assertEqual(diff, rebalance_diff(before, after, KEYS))

    def test_empty_keys(self) -> None:
        diff = rebalance_diff(build_ring(["a"]), build_ring(["b"]), [])
        self.assertEqual(diff, RebalanceDiff(("b",), ("a",), (), 0))
        self.assertEqual(diff.moved_fraction, 0.0)

    def test_empty_rings_without_keys(self) -> None:
        diff = rebalance_diff(build_ring([]), build_ring(["a"]), [])
        self.assertEqual(diff.added_nodes, ("a",))

    def test_empty_ring_with_keys(self) -> None:
        with self.assertRaisesRegex(HashRingError, "ring has no nodes"):
            rebalance_diff(build_ring(["a"]), build_ring([]), ["k"])

    def test_invalid_rings(self) -> None:
        with self.assertRaisesRegex(HashRingError, "HashRing instances"):
            rebalance_diff(build_ring(["a"]), ["a"], KEYS)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "keys must be strings"):
            rebalance_diff(ring, ring, ["k", 3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
