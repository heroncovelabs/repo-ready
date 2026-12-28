import dataclasses
import unittest

from repo_ready.d28b_hash_ring_148 import (
    DEFAULT_VNODES,
    MAX_NAME_LENGTH,
    MAX_VNODES,
    HashRing,
    HashRingError,
    Move,
    assign,
    build_ring,
    hash_position,
    locate,
    rebalance_diff,
)

KEYS = [f"key-{index}" for index in range(500)]


class TestHashPosition(unittest.TestCase):
    def test_is_stable_sha256_prefix(self) -> None:
        self.assertEqual(hash_position(""), 0xE3B0C44298FC1C14)
        self.assertEqual(hash_position("abc"), 0xBA7816BF8F01CFEA)

    def test_fits_in_64_bits(self) -> None:
        for key in KEYS[:50]:
            self.assertLess(hash_position(key), 2**64)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(HashRingError):
            hash_position(b"abc")


class TestBuildRing(unittest.TestCase):
    def test_places_vnodes_per_node(self) -> None:
        ring = build_ring(["b", "a"], vnodes=3)
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(ring.vnodes, 3)
        self.assertEqual(len(ring.points), 6)
        self.assertEqual(list(ring.points), sorted(ring.points))
        self.assertEqual(sorted(node for _, node in ring.points), ["a"] * 3 + ["b"] * 3)
        self.assertIn((hash_position("a#0"), "a"), ring.points)

    def test_default_vnodes(self) -> None:
        self.assertEqual(len(build_ring(["a"]).points), DEFAULT_VNODES)

    def test_node_order_does_not_matter(self) -> None:
        self.assertEqual(build_ring(["a", "b", "c"]), build_ring(("c", "a", "b")))
        self.assertEqual(build_ring(iter(["x", "y"])), build_ring(["y", "x"]))

    def test_empty_ring(self) -> None:
        ring = build_ring([])
        self.assertEqual((ring.nodes, ring.points), ((), ()))

    def test_vnode_boundaries(self) -> None:
        self.assertEqual(len(build_ring(["a"], vnodes=1).points), 1)
        self.assertEqual(len(build_ring(["a"], vnodes=MAX_VNODES).points), MAX_VNODES)

    def test_ring_is_frozen(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ring.vnodes = 2  # type: ignore[misc]

    def test_rejects_bad_vnodes(self) -> None:
        for vnodes in (0, -1, MAX_VNODES + 1, True, 2.0, "8", None):
            with self.subTest(vnodes=vnodes), self.assertRaises(HashRingError):
                build_ring(["a"], vnodes=vnodes)  # type: ignore[arg-type]

    def test_rejects_bad_nodes(self) -> None:
        bad = [
            "abc",
            None,
            5,
            ["a", "a"],
            [""],
            [" a"],
            ["a\n"],
            ["a\tb"],
            [3],
            [None],
            ["x" * (MAX_NAME_LENGTH + 1)],
        ]
        for nodes in bad:
            with self.subTest(nodes=nodes), self.assertRaises(HashRingError):
                build_ring(nodes)  # type: ignore[arg-type]

    def test_accepts_longest_name(self) -> None:
        name = "x" * MAX_NAME_LENGTH
        self.assertEqual(build_ring([name]).nodes, (name,))


class TestLocate(unittest.TestCase):
    def test_single_node_owns_everything(self) -> None:
        ring = build_ring(["only"], vnodes=1)
        self.assertEqual({locate(ring, key) for key in KEYS}, {"only"})

    def test_owner_is_first_point_clockwise(self) -> None:
        ring = build_ring(["a", "b", "c"], vnodes=4)
        for key in KEYS[:100]:
            position = hash_position(key)
            following = [point for point in ring.points if point[0] >= position]
            expected = (following or list(ring.points))[0][1]
            self.assertEqual(locate(ring, key), expected)

    def test_wraps_past_last_point(self) -> None:
        ring = build_ring(["a", "b"], vnodes=2)
        last_position, _ = ring.points[-1]
        key = next(k for k in (f"w{i}" for i in range(100_000)) if hash_position(k) > last_position)
        self.assertEqual(locate(ring, key), ring.points[0][1])

    def test_is_deterministic(self) -> None:
        first = build_ring(["n1", "n2", "n3"])
        second = build_ring(["n3", "n2", "n1"])
        self.assertEqual([locate(first, k) for k in KEYS], [locate(second, k) for k in KEYS])

    def test_spreads_keys_across_nodes(self) -> None:
        owners = assign(build_ring(["a", "b", "c", "d"]), KEYS).values()
        counts = {node: list(owners).count(node) for node in "abcd"}
        for node, count in counts.items():
            with self.subTest(node=node):
                self.assertGreater(count, len(KEYS) // 8)

    def test_empty_key_is_valid(self) -> None:
        self.assertIn(locate(build_ring(["a", "b"]), ""), {"a", "b"})

    def test_rejects_empty_ring(self) -> None:
        with self.assertRaises(HashRingError):
            locate(build_ring([]), "k")

    def test_rejects_bad_arguments(self) -> None:
        ring = build_ring(["a"])
        for key in (None, 1, b"k"):
            with self.subTest(key=key), self.assertRaises(HashRingError):
                locate(ring, key)  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            locate({"nodes": ["a"]}, "k")  # type: ignore[arg-type]


class TestAssign(unittest.TestCase):
    def test_maps_sorted_distinct_keys(self) -> None:
        ring = build_ring(["a", "b"])
        result = assign(ring, ["z", "m", "a", "m"])
        self.assertEqual(list(result), ["a", "m", "z"])
        self.assertEqual(result, {key: locate(ring, key) for key in ("a", "m", "z")})

    def test_empty_keys(self) -> None:
        self.assertEqual(assign(build_ring(["a"]), []), {})
        self.assertEqual(assign(build_ring([]), []), {})

    def test_rejects_bad_keys(self) -> None:
        ring = build_ring(["a"])
        for keys in ("abc", None, 3, ["ok", 4]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                assign(ring, keys)  # type: ignore[arg-type]

    def test_rejects_keys_on_empty_ring(self) -> None:
        with self.assertRaises(HashRingError):
            assign(build_ring([]), ["k"])


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_move_nothing(self) -> None:
        ring = build_ring(["a", "b", "c"])
        self.assertEqual(rebalance_diff(ring, build_ring(["c", "b", "a"]), KEYS), ())

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        old = build_ring(["a", "b", "c"])
        new = build_ring(["a", "b", "c", "d"])
        moves = rebalance_diff(old, new, KEYS)
        self.assertTrue(moves)
        self.assertEqual({move.target for move in moves}, {"d"})
        self.assertLess(len(moves), len(KEYS) // 2)
        before, after = assign(old, KEYS), assign(new, KEYS)
        for move in moves:
            self.assertEqual((move.source, move.target), (before[move.key], after[move.key]))
        self.assertEqual({m.key for m in moves}, {k for k in KEYS if before[k] != after[k]})

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = build_ring(["a", "b", "c", "d"])
        new = build_ring(["a", "b", "c"])
        moves = rebalance_diff(old, new, KEYS)
        self.assertEqual({move.source for move in moves}, {"d"})
        self.assertEqual(len(moves), list(assign(old, KEYS).values()).count("d"))

    def test_moves_are_sorted_by_key(self) -> None:
        moves = rebalance_diff(build_ring(["a"]), build_ring(["a", "b"]), reversed(KEYS))
        self.assertEqual([move.key for move in moves], sorted(move.key for move in moves))

    def test_vnode_change_is_reported(self) -> None:
        moves = rebalance_diff(build_ring(["a", "b"], vnodes=1), build_ring(["a", "b"], vnodes=128), KEYS)
        self.assertTrue(all(move.source in {"a", "b"} and move.target in {"a", "b"} for move in moves))

    def test_empty_rings_and_keys(self) -> None:
        empty, ring = build_ring([]), build_ring(["a"])
        self.assertEqual(rebalance_diff(empty, empty, KEYS), ())
        self.assertEqual(rebalance_diff(ring, empty, []), ())
        self.assertEqual(rebalance_diff(empty, ring, ["k"]), (Move(key="k", source=None, target="a"),))
        self.assertEqual(rebalance_diff(ring, empty, ["k"]), (Move(key="k", source="a", target=None),))

    def test_rejects_bad_arguments(self) -> None:
        ring = build_ring(["a"])
        with self.assertRaises(HashRingError):
            rebalance_diff(None, ring, [])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, "ring", [])  # type: ignore[arg-type]
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, "keys")
        with self.assertRaises(HashRingError):
            rebalance_diff(ring, ring, [None])  # type: ignore[list-item]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(HashRingError, ValueError))
        self.assertIsInstance(build_ring([]), HashRing)


if __name__ == "__main__":
    unittest.main()
