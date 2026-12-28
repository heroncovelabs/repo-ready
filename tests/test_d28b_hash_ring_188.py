import unittest

from repo_ready.d28b_hash_ring_188 import (
    DEFAULT_VNODES,
    MAX_VNODES,
    MAX_WEIGHT,
    HashRing,
    HashRingError,
    KeyMove,
    RingNode,
    hash_position,
    rebalance_diff,
)

KEYS = [f"key-{i}" for i in range(500)]


def ring(*names: str, vnodes: int = DEFAULT_VNODES) -> HashRing:
    return HashRing(tuple(RingNode(name) for name in names), vnodes)


class TestHashPosition(unittest.TestCase):
    def test_known_value_is_stable(self) -> None:
        # First 8 bytes of sha256(b"") interpreted big-endian.
        self.assertEqual(hash_position(""), 0xE3B0C44298FC1C14)

    def test_range(self) -> None:
        for key in KEYS[:50]:
            self.assertTrue(0 <= hash_position(key) < 2**64)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"x"):
            with self.subTest(value=value), self.assertRaises(HashRingError):
                hash_position(value)


class TestRingNode(unittest.TestCase):
    def test_defaults_and_boundaries(self) -> None:
        self.assertEqual(RingNode("a").weight, 1)
        self.assertEqual(RingNode("a", MAX_WEIGHT).weight, MAX_WEIGHT)

    def test_rejects_invalid(self) -> None:
        bad = [
            ("", 1),
            ("   ", 1),
            (" a", 1),
            ("a\nb", 1),
            (None, 1),
            ("a", 0),
            ("a", -1),
            ("a", MAX_WEIGHT + 1),
            ("a", True),
            ("a", 1.0),
            ("a", "2"),
        ]
        for name, weight in bad:
            with self.subTest(name=name, weight=weight), self.assertRaises(HashRingError):
                RingNode(name, weight)


class TestHashRing(unittest.TestCase):
    def test_empty_ring(self) -> None:
        empty = HashRing()
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.node_names, ())
        with self.assertRaises(HashRingError):
            empty.locate("k")
        with self.assertRaises(HashRingError):
            empty.preference_list("k", 1)
        self.assertEqual(empty.assign([]), {})

    def test_virtual_node_count_respects_weight(self) -> None:
        r = HashRing((RingNode("a"), RingNode("b", 3)), vnodes=10)
        self.assertEqual(len(r), 40)
        self.assertEqual(HashRing((RingNode("a"),), vnodes=MAX_VNODES).vnodes, MAX_VNODES)

    def test_single_node_owns_everything(self) -> None:
        r = ring("only", vnodes=1)
        self.assertEqual(set(r.assign(KEYS).values()), {"only"})

    def test_input_order_does_not_matter(self) -> None:
        forward = ring("a", "b", "c")
        backward = ring("c", "b", "a")
        self.assertEqual(forward, backward)
        self.assertEqual(forward.node_names, ("a", "b", "c"))
        self.assertEqual(forward.assign(KEYS), backward.assign(KEYS))

    def test_locate_is_deterministic_and_uses_every_node(self) -> None:
        r = ring("a", "b", "c")
        self.assertEqual([r.locate(k) for k in KEYS], [ring("a", "b", "c").locate(k) for k in KEYS])
        self.assertEqual(set(r.assign(KEYS).values()), {"a", "b", "c"})

    def test_wraps_around_past_last_position(self) -> None:
        r = ring("a", "b", vnodes=1)
        first_owner = r._owners[0]
        beyond_last = next(k for k in KEYS if hash_position(k) > r._positions[-1])
        self.assertEqual(r.locate(beyond_last), first_owner)

    def test_weight_shifts_share(self) -> None:
        r = HashRing((RingNode("light"), RingNode("heavy", 4)))
        owners = list(r.assign(KEYS).values())
        self.assertGreater(owners.count("heavy"), owners.count("light"))

    def test_assign_sorts_and_dedupes(self) -> None:
        r = ring("a", "b")
        result = r.assign(["z", "a", "z", ""])
        self.assertEqual(list(result), ["", "a", "z"])

    def test_preference_list(self) -> None:
        r = ring("a", "b", "c")
        for key in KEYS[:50]:
            prefs = r.preference_list(key, 2)
            self.assertEqual(len(prefs), 2)
            self.assertEqual(len(set(prefs)), 2)
            self.assertEqual(prefs[0], r.locate(key))
        self.assertEqual(sorted(r.preference_list("k", 10)), ["a", "b", "c"])
        self.assertEqual(r.preference_list("k", 1), (r.locate("k"),))

    def test_with_and_without_node(self) -> None:
        r = ring("a", "b")
        grown = r.with_node(RingNode("c"))
        self.assertEqual(grown, ring("a", "b", "c"))
        self.assertEqual(grown.without_node("c"), r)
        with self.assertRaises(HashRingError):
            r.with_node(RingNode("a"))
        with self.assertRaises(HashRingError):
            r.without_node("missing")

    def test_rejects_invalid(self) -> None:
        bad = [
            {"nodes": (RingNode("a"), RingNode("a"))},
            {"nodes": ("a",)},
            {"nodes": "ab"},
            {"nodes": 3},
            {"nodes": (), "vnodes": 0},
            {"nodes": (), "vnodes": MAX_VNODES + 1},
            {"nodes": (), "vnodes": True},
            {"nodes": (), "vnodes": "8"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(HashRingError):
                HashRing(**kwargs)

    def test_rejects_bad_keys_and_counts(self) -> None:
        r = ring("a")
        with self.assertRaises(HashRingError):
            r.locate(5)
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(HashRingError):
                r.preference_list("k", count)
        for keys in ("abc", b"abc", None, [1]):
            with self.subTest(keys=keys), self.assertRaises(HashRingError):
                r.assign(keys)


class TestRebalanceDiff(unittest.TestCase):
    def test_identical_rings_have_no_moves(self) -> None:
        r = ring("a", "b")
        self.assertEqual(rebalance_diff(r, ring("b", "a"), KEYS), ())

    def test_empty_keys_yield_no_moves_even_for_empty_ring(self) -> None:
        self.assertEqual(rebalance_diff(HashRing(), ring("a"), []), ())

    def test_adding_node_only_moves_keys_to_it(self) -> None:
        old = ring("a", "b", "c")
        new = old.with_node(RingNode("d"))
        moves = rebalance_diff(old, new, KEYS)
        self.assertTrue(moves)
        self.assertTrue(all(move.target == "d" for move in moves))
        self.assertTrue(all(move.source == old.locate(move.key) for move in moves))
        # Consistent hashing moves roughly 1/4 of keys, far fewer than all of them.
        self.assertLess(len(moves), len(KEYS) // 2)

    def test_removing_node_only_moves_its_keys(self) -> None:
        old = ring("a", "b", "c")
        new = old.without_node("b")
        moves = rebalance_diff(old, new, KEYS)
        owned_by_b = [k for k, owner in old.assign(KEYS).items() if owner == "b"]
        self.assertEqual([move.key for move in moves], owned_by_b)
        self.assertTrue(all(move.source == "b" and move.target in {"a", "c"} for move in moves))

    def test_moves_are_sorted_and_deduplicated(self) -> None:
        old = ring("a")
        new = ring("b")
        moves = rebalance_diff(old, new, ["z", "m", "z", "a"])
        self.assertEqual(
            moves,
            (KeyMove("a", "a", "b"), KeyMove("m", "a", "b"), KeyMove("z", "a", "b")),
        )

    def test_rejects_invalid(self) -> None:
        r = ring("a")
        with self.assertRaises(HashRingError):
            rebalance_diff(r, "ring", ["k"])
        with self.assertRaises(HashRingError):
            rebalance_diff(r, r, "k")
        with self.assertRaises(HashRingError):
            rebalance_diff(HashRing(), r, ["k"])


if __name__ == "__main__":
    unittest.main()
