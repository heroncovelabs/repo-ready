import hashlib

import pytest

from repo_ready.consistent_hash_ring_router_m23p1 import (
    DEFAULT_VNODES,
    ConsistentHashRing,
    EmptyRingError,
    HashRingError,
    ring_position,
)

KEYS = [f"key-{index}" for index in range(2000)]


def _assignments(ring: ConsistentHashRing) -> dict[str, str]:
    return {key: ring.get_node(key) for key in KEYS}


# ring_position


def test_ring_position_uses_first_eight_bytes_of_sha256() -> None:
    expected = int.from_bytes(hashlib.sha256(b"hello").digest()[:8], "big")
    assert ring_position("hello") == expected


def test_ring_position_encodes_unicode_as_utf8() -> None:
    expected = int.from_bytes(hashlib.sha256("ключ".encode()).digest()[:8], "big")
    assert ring_position("ключ") == expected


def test_ring_position_is_within_64_bits() -> None:
    assert all(0 <= ring_position(key) < 2**64 for key in KEYS[:100])


def test_ring_position_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        ring_position(b"bytes")  # type: ignore[arg-type]


# construction


def test_default_vnodes() -> None:
    assert ConsistentHashRing().vnodes == DEFAULT_VNODES == 100


def test_empty_ring_has_no_nodes() -> None:
    ring = ConsistentHashRing()
    assert len(ring) == 0
    assert ring.nodes == ()


def test_nodes_are_sorted_and_contained() -> None:
    ring = ConsistentHashRing(["c", "a", "b"], vnodes=5)
    assert ring.nodes == ("a", "b", "c")
    assert len(ring) == 3
    assert "a" in ring
    assert "z" not in ring


def test_accepts_generator_of_nodes() -> None:
    ring = ConsistentHashRing((f"n{index}" for index in range(3)), vnodes=2)
    assert ring.nodes == ("n0", "n1", "n2")


@pytest.mark.parametrize("vnodes", [0, -1])
def test_rejects_non_positive_vnodes(vnodes: int) -> None:
    with pytest.raises(HashRingError, match="vnodes must be >= 1"):
        ConsistentHashRing(vnodes=vnodes)


@pytest.mark.parametrize("vnodes", [1.5, "10", None, True])
def test_rejects_non_int_vnodes(vnodes: object) -> None:
    with pytest.raises(TypeError, match="vnodes must be an int"):
        ConsistentHashRing(vnodes=vnodes)  # type: ignore[arg-type]


def test_rejects_single_string_as_nodes() -> None:
    with pytest.raises(TypeError, match="not a single str"):
        ConsistentHashRing("abc")


def test_rejects_duplicate_nodes_in_constructor() -> None:
    with pytest.raises(HashRingError, match="already on the ring"):
        ConsistentHashRing(["a", "a"])


# add_node / remove_node


@pytest.mark.parametrize("node", ["", "   "])
def test_add_node_rejects_blank_names(node: str) -> None:
    with pytest.raises(HashRingError, match="non-empty"):
        ConsistentHashRing().add_node(node)


@pytest.mark.parametrize("node", [1, None, b"a"])
def test_add_node_rejects_non_str(node: object) -> None:
    with pytest.raises(TypeError, match="node must be a str"):
        ConsistentHashRing().add_node(node)  # type: ignore[arg-type]


def test_add_node_rejects_duplicate() -> None:
    ring = ConsistentHashRing(["a"])
    with pytest.raises(HashRingError, match="already on the ring"):
        ring.add_node("a")
    assert ring.nodes == ("a",)


def test_remove_node_rejects_missing_node() -> None:
    ring = ConsistentHashRing(["a"])
    with pytest.raises(HashRingError, match="not on the ring"):
        ring.remove_node("b")
    assert ring.nodes == ("a",)


def test_remove_node_rejects_invalid_name() -> None:
    ring = ConsistentHashRing(["a"])
    with pytest.raises(TypeError):
        ring.remove_node(None)  # type: ignore[arg-type]
    with pytest.raises(HashRingError):
        ring.remove_node("")


def test_remove_last_node_empties_ring() -> None:
    ring = ConsistentHashRing(["a"])
    ring.remove_node("a")
    assert len(ring) == 0
    with pytest.raises(EmptyRingError):
        ring.get_node("key")


def test_remove_then_readd_restores_assignments() -> None:
    ring = ConsistentHashRing(["a", "b", "c"], vnodes=20)
    before = _assignments(ring)
    ring.remove_node("b")
    ring.add_node("b")
    assert _assignments(ring) == before


# get_node


def test_get_node_on_empty_ring_raises() -> None:
    with pytest.raises(EmptyRingError, match="empty ring"):
        ConsistentHashRing().get_node("key")


def test_empty_ring_error_is_hash_ring_error() -> None:
    assert issubclass(EmptyRingError, HashRingError)
    assert issubclass(HashRingError, ValueError)


def test_get_node_rejects_non_str_key() -> None:
    ring = ConsistentHashRing(["a"])
    with pytest.raises(TypeError, match="key must be a str"):
        ring.get_node(42)  # type: ignore[arg-type]


def test_single_node_owns_every_key() -> None:
    ring = ConsistentHashRing(["only"], vnodes=3)
    assert set(_assignments(ring).values()) == {"only"}


def test_empty_key_is_routable() -> None:
    ring = ConsistentHashRing(["a", "b"], vnodes=10)
    assert ring.get_node("") in {"a", "b"}


def test_routes_to_first_point_at_or_after_key_position() -> None:
    ring = ConsistentHashRing(["a", "b", "c"], vnodes=4)
    points = sorted(
        (ring_position(f"{node}#{index}"), node)
        for node in ("a", "b", "c")
        for index in range(4)
    )
    for key in KEYS[:200]:
        position = ring_position(key)
        expected = next((node for point, node in points if point >= position), points[0][1])
        assert ring.get_node(key) == expected


def test_key_exactly_on_a_point_maps_to_that_point() -> None:
    ring = ConsistentHashRing(["a", "b", "c"], vnodes=4)
    # "b#2" is also a valid key string whose position equals b's third point.
    assert ring.get_node("b#2") == "b"


def test_key_past_last_point_wraps_to_first_point() -> None:
    ring = ConsistentHashRing(["a", "b", "c"], vnodes=4)
    points = sorted(
        (ring_position(f"{node}#{index}"), node)
        for node in ("a", "b", "c")
        for index in range(4)
    )
    wrapping = [key for key in KEYS if ring_position(key) > points[-1][0]]
    assert wrapping
    assert all(ring.get_node(key) == points[0][1] for key in wrapping)


def test_routing_is_independent_of_insertion_order() -> None:
    first = ConsistentHashRing(["a", "b", "c", "d"], vnodes=16)
    second = ConsistentHashRing(["d", "b", "a", "c"], vnodes=16)
    assert _assignments(first) == _assignments(second)


def test_routing_is_stable_known_values() -> None:
    # Pinned values guard against accidental changes to the hashing scheme.
    ring = ConsistentHashRing(["node-a", "node-b", "node-c"], vnodes=10)
    expected = {
        "alpha": "node-a",
        "beta": "node-a",
        "gamma": "node-b",
        "delta": "node-c",
        "epsilon": "node-b",
        "zeta": "node-c",
    }
    assert {key: ring.get_node(key) for key in expected} == expected
    assert ring_position("alpha") == 10291840798112322974


def test_distribution_is_reasonably_balanced_with_vnodes() -> None:
    ring = ConsistentHashRing([f"n{index}" for index in range(4)], vnodes=200)
    counts: dict[str, int] = {}
    for node in _assignments(ring).values():
        counts[node] = counts.get(node, 0) + 1
    assert set(counts) == set(ring.nodes)
    ideal = len(KEYS) / 4
    assert all(0.7 * ideal <= count <= 1.3 * ideal for count in counts.values())


def test_vnodes_count_changes_placement() -> None:
    few = ConsistentHashRing(["a", "b", "c"], vnodes=1)
    many = ConsistentHashRing(["a", "b", "c"], vnodes=50)
    assert _assignments(few) != _assignments(many)


# minimal key movement


def test_adding_node_only_moves_keys_to_new_node() -> None:
    ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=50)
    before = _assignments(ring)
    ring.add_node("e")
    after = _assignments(ring)
    moved = [key for key in KEYS if before[key] != after[key]]
    assert moved
    assert all(after[key] == "e" for key in moved)
    # Roughly 1/5 of keys should move; far fewer than a full reshuffle.
    assert len(moved) < len(KEYS) * 0.35


def test_removing_node_only_moves_its_keys() -> None:
    ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=50)
    before = _assignments(ring)
    ring.remove_node("c")
    after = _assignments(ring)
    for key in KEYS:
        if before[key] == "c":
            assert after[key] != "c"
        else:
            assert after[key] == before[key]


# get_nodes


def test_get_nodes_first_entry_matches_get_node() -> None:
    ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=10)
    for key in KEYS[:200]:
        assert ring.get_nodes(key, 1) == (ring.get_node(key),)
        assert ring.get_nodes(key, 3)[0] == ring.get_node(key)


def test_get_nodes_returns_distinct_nodes() -> None:
    ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=10)
    for key in KEYS[:200]:
        nodes = ring.get_nodes(key, 4)
        assert sorted(nodes) == ["a", "b", "c", "d"]


def test_get_nodes_prefixes_are_consistent() -> None:
    ring = ConsistentHashRing(["a", "b", "c", "d"], vnodes=10)
    for key in KEYS[:100]:
        assert ring.get_nodes(key, 3)[:2] == ring.get_nodes(key, 2)


def test_get_nodes_follows_ring_order() -> None:
    ring = ConsistentHashRing(["a", "b", "c"], vnodes=3)
    points = sorted(
        (ring_position(f"{node}#{index}"), node)
        for node in ("a", "b", "c")
        for index in range(3)
    )
    key = "some-key"
    position = ring_position(key)
    start = next((i for i, (point, _) in enumerate(points) if point >= position), 0)
    walk: list[str] = []
    for offset in range(len(points)):
        node = points[(start + offset) % len(points)][1]
        if node not in walk:
            walk.append(node)
    assert ring.get_nodes(key, 3) == tuple(walk)


@pytest.mark.parametrize("count", [0, -2])
def test_get_nodes_rejects_non_positive_count(count: int) -> None:
    ring = ConsistentHashRing(["a", "b"])
    with pytest.raises(HashRingError, match="count must be >= 1"):
        ring.get_nodes("key", count)


def test_get_nodes_rejects_count_above_node_count() -> None:
    ring = ConsistentHashRing(["a", "b"])
    with pytest.raises(HashRingError, match="exceeds the number of nodes"):
        ring.get_nodes("key", 3)


@pytest.mark.parametrize("count", [1.0, "2", None, True])
def test_get_nodes_rejects_non_int_count(count: object) -> None:
    ring = ConsistentHashRing(["a", "b"])
    with pytest.raises(TypeError, match="count must be an int"):
        ring.get_nodes("key", count)  # type: ignore[arg-type]


def test_get_nodes_on_empty_ring_raises() -> None:
    with pytest.raises(EmptyRingError, match="empty ring"):
        ConsistentHashRing().get_nodes("key", 1)


def test_get_nodes_rejects_non_str_key() -> None:
    ring = ConsistentHashRing(["a", "b"])
    with pytest.raises(TypeError, match="key must be a str"):
        ring.get_nodes(None, 1)  # type: ignore[arg-type]
