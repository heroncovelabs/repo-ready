import hashlib
import unittest
from unittest import mock

from repo_ready import consistent_hash_ring_router_n23p1 as ring_module
from repo_ready.consistent_hash_ring_router_n23p1 import (
    DEFAULT_VIRTUAL_NODES,
    ConsistentHashRing,
    EmptyRingError,
    hash_key,
)

KEYS = [f"key-{index}" for index in range(1000)]


def _position(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _expected_owner(key: str, nodes: list[str], virtual_nodes: int) -> str:
    """Brute-force reference for the ring lookup."""
    points = [(_position(f"{n}#{i}"), n) for n in nodes for i in range(virtual_nodes)]
    target = _position(key)
    at_or_after = [point for point in points if point[0] >= target]
    return min(at_or_after or points)[1]


def _routes(ring: ConsistentHashRing) -> dict[str, str]:
    return {key: ring.get_node(key) for key in KEYS}


class TestHashKey(unittest.TestCase):
    def test_known_sha256_vectors(self) -> None:
        self.assertEqual(
            hash_key(""),
            0xE3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855,
        )
        self.assertEqual(
            hash_key("abc"),
            0xBA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD,
        )

    def test_non_ascii_is_hashed_as_utf8(self) -> None:
        self.assertEqual(hash_key("é"), _position("é"))

    def test_invalid_keys(self) -> None:
        for bad in (None, 1, b"abc"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                hash_key(bad)
        with self.assertRaises(ValueError):
            hash_key("\ud800")


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        ring = ConsistentHashRing()
        self.assertEqual(ring.nodes, ())
        self.assertEqual(ring.virtual_nodes, DEFAULT_VIRTUAL_NODES)

    def test_nodes_are_sorted_and_accept_generators(self) -> None:
        ring = ConsistentHashRing((name for name in ["c", "a", "b"]), virtual_nodes=1)
        self.assertEqual(ring.nodes, ("a", "b", "c"))
        self.assertEqual(ring.virtual_nodes, 1)

    def test_invalid_virtual_nodes(self) -> None:
        for bad in (True, 1.5, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ConsistentHashRing(["a"], virtual_nodes=bad)
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConsistentHashRing(["a"], virtual_nodes=bad)

    def test_invalid_nodes(self) -> None:
        for bad in ("abc", b"abc", [1], [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ConsistentHashRing(bad)
        for bad in ([""], ["a", "a"], ["\ud800"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConsistentHashRing(bad)


class TestRouting(unittest.TestCase):
    def test_matches_brute_force_reference(self) -> None:
        nodes = ["alpha", "beta", "gamma"]
        for virtual_nodes in (1, 7):
            ring = ConsistentHashRing(nodes, virtual_nodes)
            for key in KEYS[:200]:
                self.assertEqual(ring.get_node(key), _expected_owner(key, nodes, virtual_nodes))

    def test_single_node_owns_every_key(self) -> None:
        ring = ConsistentHashRing(["only"], virtual_nodes=3)
        self.assertEqual(set(_routes(ring).values()), {"only"})
        self.assertEqual(ring.get_node(""), "only")

    def test_key_on_a_point_belongs_to_that_point(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"], virtual_nodes=2)
        for node in ring.nodes:
            for index in range(2):
                self.assertEqual(ring.get_node(f"{node}#{index}"), node)

    def test_key_past_last_point_wraps_to_first(self) -> None:
        points = sorted((_position(f"{node}#0"), node) for node in ("a", "b"))
        key = next(key for key in KEYS if _position(key) > points[-1][0])
        ring = ConsistentHashRing(["a", "b"], virtual_nodes=1)
        self.assertEqual(ring.get_node(key), points[0][1])

    def test_insertion_order_does_not_matter(self) -> None:
        first = ConsistentHashRing(["a", "b", "c"])
        second = ConsistentHashRing(["c", "a", "b"])
        self.assertEqual(_routes(first), _routes(second))

    def test_every_node_receives_keys(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"])
        self.assertEqual(set(_routes(ring).values()), {"a", "b", "c"})

    def test_colliding_positions_resolve_by_node_name(self) -> None:
        with mock.patch.object(ring_module, "hash_key", return_value=5):
            for order in (["a", "b"], ["b", "a"]):
                ring = ConsistentHashRing(order, virtual_nodes=2)
                self.assertEqual(ring.get_node("anything"), "a")
                ring.remove_node("a")
                self.assertEqual(ring.get_node("anything"), "b")

    def test_empty_ring(self) -> None:
        with self.assertRaises(EmptyRingError):
            ConsistentHashRing().get_node("key")
        self.assertTrue(issubclass(EmptyRingError, LookupError))

    def test_invalid_key(self) -> None:
        for ring in (ConsistentHashRing(), ConsistentHashRing(["a"])):
            with self.assertRaises(TypeError):
                ring.get_node(1)
            with self.assertRaises(ValueError):
                ring.get_node("\ud800")


class TestMembershipChanges(unittest.TestCase):
    def test_add_only_moves_keys_to_the_new_node(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"])
        before = _routes(ring)
        ring.add_node("d")
        after = _routes(ring)
        moved = [key for key in KEYS if before[key] != after[key]]
        self.assertTrue(moved)
        self.assertLess(len(moved), len(KEYS))
        self.assertEqual({after[key] for key in moved}, {"d"})

    def test_remove_only_moves_keys_of_the_removed_node(self) -> None:
        ring = ConsistentHashRing(["a", "b", "c"])
        before = _routes(ring)
        ring.remove_node("b")
        after = _routes(ring)
        self.assertEqual(ring.nodes, ("a", "c"))
        for key in KEYS:
            if before[key] == "b":
                self.assertIn(after[key], {"a", "c"})
            else:
                self.assertEqual(after[key], before[key])

    def test_add_then_remove_restores_routes(self) -> None:
        ring = ConsistentHashRing(["a", "b"])
        before = _routes(ring)
        ring.add_node("c")
        ring.remove_node("c")
        self.assertEqual(_routes(ring), before)

    def test_removing_last_node_empties_ring(self) -> None:
        ring = ConsistentHashRing(["a"])
        ring.remove_node("a")
        self.assertEqual(ring.nodes, ())
        with self.assertRaises(EmptyRingError):
            ring.get_node("key")

    def test_invalid_changes_leave_ring_unchanged(self) -> None:
        ring = ConsistentHashRing(["a", "b"])
        before = _routes(ring)
        for change, node, error in (
            (ring.add_node, "a", ValueError),
            (ring.add_node, "", ValueError),
            (ring.add_node, "\ud800", ValueError),
            (ring.add_node, 1, TypeError),
            (ring.remove_node, "missing", ValueError),
            (ring.remove_node, "", ValueError),
            (ring.remove_node, None, TypeError),
        ):
            with self.subTest(node=node), self.assertRaises(error):
                change(node)
        self.assertEqual(ring.nodes, ("a", "b"))
        self.assertEqual(_routes(ring), before)


if __name__ == "__main__":
    unittest.main()
