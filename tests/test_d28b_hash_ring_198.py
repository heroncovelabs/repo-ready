import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_198 import (
    DEFAULT_REPLICAS,
    MAX_REPLICAS,
    MAX_WEIGHT,
    RING_SIZE,
    HashRingError,
    Move,
    RebalanceDiff,
    VirtualNode,
    build_ring,
    hash_position,
    place_keys,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(2000)]


class TestHashPosition(unittest.TestCase):
    def test_matches_sha256_prefix(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"alpha").digest()[:8], "big")
        self.assertEqual(hash_position("alpha"), expected)

    def test_range_and_empty_text(self) -> None:
        for text in ("", "a", "ключ", "x" * 10_000):
            self.assertTrue(0 <= hash_position(text) < RING_SIZE)

    def test_rejects_non_str_and_surrogates(self) -> None:
        for bad in (b"alpha", 1, None):
            with self.assertRaises(HashRingError):
                hash_position(bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(HashRingError, "UTF-8"):
            hash_position("\ud800")


class TestBuildRing(unittest.TestCase):
    def test_virtual_node_layout(self) -> None:
        ring = build_ring(["b", "a"], replicas=3)
        self.assertEqual(ring.replicas, 3)
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(ring.weights, (("a", 1), ("b", 1)))
        self.assertEqual(len(ring.vnodes), 6)
        self.assertEqual(list(ring.vnodes), sorted(ring.vnodes))
        self.assertIn(VirtualNode(hash_position("a#2"), "a", 2), ring.vnodes)
        self.assertEqual(
            sorted((v.node_id, v.index) for v in ring.vnodes),
            [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)],
        )

    def test_default_replicas(self) -> None:
        ring = build_ring(["solo"])
        self.assertEqual(len(ring.vnodes), DEFAULT_REPLICAS)

    def test_weights_multiply_virtual_nodes(self) -> None:
        ring = build_ring({"small": 1, "big": 3}, replicas=4)
        counts = {node: sum(v.node_id == node for v in ring.vnodes) for node in ring.nodes}
        self.assertEqual(counts, {"big": 12, "small": 4})
        self.assertEqual(ring.weights, (("big", 3), ("small", 1)))

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["a", "b", "c"]), build_ring(["c", "a", "b"]))
        self.assertEqual(build_ring({"a": 2, "b": 1}), build_ring({"b": 1, "a": 2}))
        self.assertEqual(build_ring(("a", "b")), build_ring(iter(["b", "a"])))

    def test_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual((ring.vnodes, ring.nodes), ((), ()))
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            ring.locate("k")
        self.assertEqual(place_keys(ring, []), {})

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(len(build_ring(["a"], replicas=1).vnodes), 1)
        self.assertEqual(len(build_ring(["a"], replicas=MAX_REPLICAS).vnodes), MAX_REPLICAS)
        self.assertEqual(len(build_ring({"a": MAX_WEIGHT}, replicas=1).vnodes), MAX_WEIGHT)

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.replicas = 2  # type: ignore[misc]
        self.assertIsInstance(ring.vnodes, tuple)


class TestBuildRingErrors(unittest.TestCase):
    def assert_invalid(self, nodes: object, pattern: str, **kwargs: object) -> None:
        with self.assertRaisesRegex(HashRingError, pattern) as ctx:
            build_ring(nodes, **kwargs)  # type: ignore[arg-type]
        self.assertIsInstance(ctx.exception, ValueError)

    def test_replicas_out_of_range_or_wrong_type(self) -> None:
        for replicas in (0, -1, MAX_REPLICAS + 1):
            self.assert_invalid(["a"], "between 1 and", replicas=replicas)
        for replicas in (True, 2.0, "4", None):
            self.assert_invalid(["a"], "replicas must be an int", replicas=replicas)

    def test_weights_out_of_range_or_wrong_type(self) -> None:
        for weight in (0, -3, MAX_WEIGHT + 1):
            self.assert_invalid({"a": weight}, "between 1 and")
        for weight in (False, 1.5, "2", None):
            self.assert_invalid({"a": weight}, "must be an int")

    def test_malformed_node_ids(self) -> None:
        self.assert_invalid([""], "non-empty")
        self.assert_invalid([" a"], "surrounding whitespace")
        self.assert_invalid(["a\n"], "surrounding whitespace")
        self.assert_invalid([1], "node id must be a str")
        self.assert_invalid([None], "node id must be a str")
        self.assert_invalid([b"a"], "node id must be a str")
        self.assert_invalid(["\udcff"], "UTF-8")

    def test_duplicate_node_ids(self) -> None:
        self.assert_invalid(["a", "b", "a"], "duplicate node id: 'a'")

    def test_non_collection_nodes(self) -> None:
        self.assert_invalid("abc", "not a single string")
        self.assert_invalid(b"abc", "not a single string")
        self.assert_invalid(42, "iterable of node ids")
        self.assert_invalid(None, "iterable of node ids")


class TestLocateAndPlace(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], replicas=1)
        self.assertEqual(set(place_keys(ring, KEYS[:100]).values()), {"only"})

    def test_locate_follows_clockwise_rule(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=8)
        positions = [v.position for v in ring.vnodes]
        for key in KEYS[:200]:
            position = hash_position(key)
            owner = next((v for v in ring.vnodes if v.position >= position), ring.vnodes[0])
            self.assertEqual(ring.locate(key), owner.node_id)
        self.assertEqual(positions, sorted(positions))

    def test_wraparound_past_last_virtual_node(self) -> None:
        ring = build_ring(["a", "b"], replicas=2)
        last = ring.vnodes[-1].position
        key = next(k for k in (f"w{i}" for i in range(100_000)) if hash_position(k) > last)
        self.assertEqual(ring.locate(key), ring.vnodes[0].node_id)

    def test_exact_vnode_position_is_owned_by_that_vnode(self) -> None:
        ring = build_ring(["a", "b", "c"], replicas=4)
        for vnode in ring.vnodes:
            self.assertEqual(ring.locate(f"{vnode.node_id}#{vnode.index}"), vnode.node_id)

    def test_place_keys_sorted_and_deduplicated(self) -> None:
        ring = build_ring(["a", "b"])
        placement = place_keys(ring, ["z", "m", "a", "m", ""])
        self.assertEqual(list(placement), ["", "a", "m", "z"])
        self.assertEqual(placement, {k: ring.locate(k) for k in placement})

    def test_placement_is_deterministic_and_stable(self) -> None:
        first = place_keys(build_ring(["n1", "n2", "n3"]), KEYS[:50])
        second = place_keys(build_ring(["n3", "n1", "n2"]), reversed(KEYS[:50]))
        self.assertEqual(first, second)
        self.assertEqual(build_ring(["n1", "n2"]).locate("user:42"), build_ring(["n2", "n1"]).locate("user:42"))

    def test_weighted_distribution_is_roughly_proportional(self) -> None:
        ring = build_ring({"light": 1, "heavy": 3}, replicas=128)
        owners = list(place_keys(ring, KEYS).values())
        heavy_share = owners.count("heavy") / len(owners)
        self.assertGreater(heavy_share, 0.65)
        self.assertLess(heavy_share, 0.85)

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaisesRegex(HashRingError, "key must be a str"):
            ring.locate(5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(HashRingError, "key must be a str"):
            place_keys(ring, ["ok", None])  # type: ignore[list-item]
        with self.assertRaisesRegex(HashRingError, "not a single string"):
            place_keys(ring, "abc")
        with self.assertRaisesRegex(HashRingError, "iterable of str"):
            place_keys(ring, 7)  # type: ignore[arg-type]
        with self.assertRaisesRegex(HashRingError, "UTF-8"):
            place_keys(ring, ["\ud83d"])

    def test_place_keys_on_empty_ring_with_keys_raises(self) -> None:
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            place_keys(build_ring([]), ["k"])


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b", "c"])
        diff = rebalance_diff(ring, build_ring(["c", "b", "a"]), KEYS[:300])
        self.assertEqual(diff, RebalanceDiff((), 300))
        self.assertEqual((diff.moved, diff.total), (0, 300))

    def test_adding_node_only_moves_keys_to_new_node(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        diff = rebalance_diff(before, after, KEYS)
        self.assertTrue(diff.moves)
        self.assertTrue(all(move.target == "d" for move in diff.moves))
        self.assertEqual(diff.total, len(KEYS))
        self.assertLess(diff.moved / diff.total, 0.4)
        placement = place_keys(before, KEYS)
        self.assertTrue(all(placement[m.key] == m.source for m in diff.moves))

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "c"])
        diff = rebalance_diff(before, after, KEYS)
        owned_by_b = [k for k, node in place_keys(before, KEYS).items() if node == "b"]
        self.assertEqual([m.key for m in diff.moves], owned_by_b)
        self.assertTrue(all(m.source == "b" and m.target in {"a", "c"} for m in diff.moves))

    def test_moves_sorted_by_key_and_deduplicated(self) -> None:
        before = build_ring(["a"])
        after = build_ring(["b"])
        diff = rebalance_diff(before, after, ["k2", "k1", "k2", "k0"])
        self.assertEqual(
            diff.moves,
            (Move("k0", "a", "b"), Move("k1", "a", "b"), Move("k2", "a", "b")),
        )
        self.assertEqual(diff.unchanged, 0)

    def test_empty_keys_and_empty_rings(self) -> None:
        empty = build_ring([])
        self.assertEqual(rebalance_diff(empty, empty, []), RebalanceDiff((), 0))
        with self.assertRaisesRegex(HashRingError, "empty ring"):
            rebalance_diff(empty, build_ring(["a"]), ["k"])

    def test_deterministic_repeat(self) -> None:
        before = build_ring({"a": 1, "b": 2}, replicas=16)
        after = build_ring({"a": 2, "b": 2}, replicas=16)
        self.assertEqual(rebalance_diff(before, after, KEYS), rebalance_diff(before, after, KEYS[::-1]))

    def test_invalid_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "key")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [1])  # type: ignore[list-item]

    def test_result_is_frozen(self) -> None:
        diff = rebalance_diff(build_ring(["a"]), build_ring(["a"]), [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.unchanged = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
