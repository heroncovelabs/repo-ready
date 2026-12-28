import dataclasses
import hashlib
import unittest

from repo_ready.d28b_hash_ring_108 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    MAX_WEIGHT,
    RING_SIZE,
    HashRing,
    HashRingError,
    Move,
    Node,
    RingPoint,
    build_ring,
    hash_position,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


class TestHashPosition(unittest.TestCase):
    def test_uses_first_eight_sha256_bytes(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"alpha").digest()[:8], "big")
        self.assertEqual(hash_position("alpha"), expected)

    def test_within_ring_bounds(self) -> None:
        for value in ("", "a", "é", "x" * 1000):
            with self.subTest(value=value):
                self.assertTrue(0 <= hash_position(value) < RING_SIZE)

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"a"):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                hash_position(bad)  # type: ignore[arg-type]


class TestNode(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        node = Node("a")
        self.assertEqual(node.weight, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            node.weight = 2  # type: ignore[misc]

    def test_rejects_bad_names(self) -> None:
        for bad in ("", "   ", " a", "a\n", None, 3):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                Node(bad)  # type: ignore[arg-type]

    def test_weight_boundaries(self) -> None:
        self.assertEqual(Node("a", 1).weight, 1)
        self.assertEqual(Node("a", MAX_WEIGHT).weight, MAX_WEIGHT)
        for bad in (0, -1, MAX_WEIGHT + 1, True, 1.0, "2"):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                Node("a", bad)  # type: ignore[arg-type]


class TestBuildRing(unittest.TestCase):
    def test_point_count_scales_with_weight_and_vnodes(self) -> None:
        ring = build_ring([Node("a", 1), Node("b", 3)], vnodes=10)
        self.assertEqual(len(ring.points), 40)
        counts = {name: sum(p.node == name for p in ring.points) for name in ring.node_names}
        self.assertEqual(counts, {"a": 10, "b": 30})

    def test_default_vnodes(self) -> None:
        ring = build_ring(["a"])
        self.assertEqual(ring.vnodes, DEFAULT_VNODES)
        self.assertEqual(len(ring.points), DEFAULT_VNODES)

    def test_points_sorted_and_positioned_by_label(self) -> None:
        ring = build_ring(["b", "a"], vnodes=5)
        self.assertEqual(list(ring.points), sorted(ring.points))
        for point in ring.points:
            self.assertEqual(point.position, hash_position(f"{point.node}#{point.replica}"))

    def test_input_order_does_not_matter(self) -> None:
        first = build_ring(["c", "a", Node("b", 2)], vnodes=8)
        second = build_ring([Node("b", 2), "c", "a"], vnodes=8)
        self.assertEqual(first, second)
        self.assertEqual(first.node_names, ("a", "b", "c"))

    def test_accepts_generator(self) -> None:
        ring = build_ring((name for name in ["x", "y"]), vnodes=1)
        self.assertEqual(ring.node_names, ("x", "y"))

    def test_vnodes_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], vnodes=1).points), 1)
        self.assertEqual(len(build_ring(["a"], vnodes=MAX_VNODES).points), MAX_VNODES)
        for bad in (0, -5, MAX_VNODES + 1, True, 2.5, "3", None):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                build_ring(["a"], vnodes=bad)  # type: ignore[arg-type]

    def test_rejects_empty_node_set(self) -> None:
        for empty in ([], (), iter([])):
            with self.subTest(empty=empty), self.assertRaises(HashRingError):
                build_ring(empty)

    def test_rejects_duplicates(self) -> None:
        for nodes in (["a", "a"], ["a", Node("a", 2)]):
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                build_ring(nodes)

    def test_rejects_malformed_nodes(self) -> None:
        for nodes in ("abc", Node("a"), [None], [1], ["a", ""], [("a", 1)]):
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                build_ring(nodes)  # type: ignore[arg-type]


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], vnodes=3)
        self.assertEqual(set(ring.assign(KEYS).values()), {"only"})

    def test_owner_is_first_point_at_or_after_key(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=4)
        for key in KEYS[:50]:
            position = hash_position(key)
            following = [p for p in ring.points if p.position >= position]
            expected = (following or list(ring.points))[0].node
            with self.subTest(key=key):
                self.assertEqual(ring.locate(key), expected)

    def test_wraps_past_top_of_ring(self) -> None:
        points = (RingPoint(10, "a", 0), RingPoint(20, "b", 0))
        ring = HashRing(nodes=(Node("a"), Node("b")), vnodes=1, points=points)
        top = next(k for k in KEYS if hash_position(k) > 20)
        self.assertEqual(ring.locate(top), "a")

    def test_exact_position_belongs_to_that_point(self) -> None:
        position = hash_position("k")
        points = (RingPoint(position - 1, "a", 0), RingPoint(position, "b", 0))
        ring = HashRing(nodes=(Node("a"), Node("b")), vnodes=1, points=points)
        self.assertEqual(ring.locate("k"), "b")

    def test_rejects_ring_without_points(self) -> None:
        with self.assertRaises(HashRingError):
            HashRing(nodes=(Node("a"),), vnodes=1, points=())

    def test_deterministic_across_builds(self) -> None:
        first = build_ring(["a", "b", "c"]).assign(KEYS)
        second = build_ring(["c", "b", "a"]).assign(KEYS)
        self.assertEqual(first, second)

    def test_spreads_keys_over_all_nodes(self) -> None:
        owners = build_ring(["a", "b", "c", "d"]).assign(KEYS)
        counts = {name: list(owners.values()).count(name) for name in "abcd"}
        for name, count in counts.items():
            with self.subTest(name=name):
                self.assertGreater(count, len(KEYS) // 10)

    def test_weight_increases_share(self) -> None:
        owners = build_ring([Node("light", 1), Node("heavy", 4)]).assign(KEYS)
        heavy = list(owners.values()).count("heavy")
        self.assertGreater(heavy, len(KEYS) // 2)

    def test_rejects_non_str_key(self) -> None:
        ring = build_ring(["a"])
        for bad in (None, 5, b"k"):
            with self.subTest(bad=bad), self.assertRaises(HashRingError):
                ring.locate(bad)  # type: ignore[arg-type]

    def test_empty_string_key_is_valid(self) -> None:
        self.assertEqual(build_ring(["a"]).locate(""), "a")


class TestAssign(unittest.TestCase):
    def test_empty_keys(self) -> None:
        self.assertEqual(build_ring(["a"]).assign([]), {})

    def test_sorted_and_deduplicated(self) -> None:
        result = build_ring(["a", "b"]).assign(["z", "m", "z", "a"])
        self.assertEqual(list(result), ["a", "m", "z"])

    def test_rejects_bad_key_in_batch(self) -> None:
        with self.assertRaises(HashRingError):
            build_ring(["a"]).assign(["ok", 7])  # type: ignore[list-item]


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_have_no_moves(self) -> None:
        ring = build_ring(["a", "b"])
        self.assertEqual(rebalance_diff(ring, ring, KEYS), ())

    def test_empty_keys(self) -> None:
        self.assertEqual(rebalance_diff(build_ring(["a"]), build_ring(["b"]), []), ())

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "b", "c", "d"])
        moves = rebalance_diff(before, after, KEYS)
        self.assertTrue(moves)
        self.assertEqual({move.target for move in moves}, {"d"})
        self.assertLess(len(moves), len(KEYS) // 2)
        owners = after.assign(KEYS)
        self.assertEqual(len(moves), list(owners.values()).count("d"))

    def test_removing_node_only_moves_its_keys(self) -> None:
        before = build_ring(["a", "b", "c"])
        after = build_ring(["a", "c"])
        moves = rebalance_diff(before, after, KEYS)
        self.assertEqual({move.source for move in moves}, {"b"})
        self.assertEqual(len(moves), list(before.assign(KEYS).values()).count("b"))

    def test_moves_sorted_by_key_and_deduplicated(self) -> None:
        before = build_ring(["a"])
        after = build_ring(["b"])
        moves = rebalance_diff(before, after, ["k2", "k1", "k2"])
        self.assertEqual(moves, (Move("k1", "a", "b"), Move("k2", "a", "b")))

    def test_rejects_non_ring_arguments(self) -> None:
        ring = build_ring(["a"])
        for before, after in ((None, ring), (ring, "ring")):
            with self.subTest(before=before, after=after), self.assertRaises(HashRingError):
                rebalance_diff(before, after, KEYS)  # type: ignore[arg-type]

    def test_rejects_bad_keys(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
