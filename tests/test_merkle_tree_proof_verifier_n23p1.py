"""Deterministic tests for repo_ready.merkle_tree_proof_verifier_n23p1."""

from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError, replace

import pytest

from repo_ready.merkle_tree_proof_verifier_n23p1 import (
    DIGEST_SIZE,
    ProofStep,
    generate_proof,
    hash_leaf,
    hash_node,
    merkle_root,
    verify_proof,
)


def _leaves(n: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(n)]


def _ref_root(leaves: list[bytes]) -> bytes:
    """Independent reference implementation used to cross-check the module."""
    level = [hashlib.sha256(b"\x00" + x).digest() for x in leaves]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            nxt.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


# --- hashing primitives -----------------------------------------------------


def test_hash_leaf_matches_domain_separated_sha256() -> None:
    assert hash_leaf(b"abc") == hashlib.sha256(b"\x00abc").digest()
    assert len(hash_leaf(b"")) == DIGEST_SIZE


def test_hash_leaf_empty_bytes_is_valid() -> None:
    assert hash_leaf(b"") == hashlib.sha256(b"\x00").digest()


def test_hash_node_matches_domain_separated_sha256() -> None:
    a, b = hash_leaf(b"a"), hash_leaf(b"b")
    assert hash_node(a, b) == hashlib.sha256(b"\x01" + a + b).digest()


def test_hash_node_is_order_sensitive() -> None:
    a, b = hash_leaf(b"a"), hash_leaf(b"b")
    assert hash_node(a, b) != hash_node(b, a)


def test_leaf_and_node_domains_differ() -> None:
    a, b = hash_leaf(b"a"), hash_leaf(b"b")
    # A leaf whose payload equals the concatenated child digests must not collide.
    assert hash_leaf(a + b) != hash_node(a, b)


def test_hash_leaf_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        hash_leaf("text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hash_leaf(None)  # type: ignore[arg-type]


def test_hash_node_rejects_non_bytes_and_bad_length() -> None:
    good = hash_leaf(b"x")
    with pytest.raises(TypeError):
        hash_node("a" * 32, good)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hash_node(good, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hash_node(b"short", good)
    with pytest.raises(ValueError):
        hash_node(good, good + b"x")


# --- root computation -------------------------------------------------------


def test_single_leaf_root_is_leaf_hash() -> None:
    assert merkle_root([b"only"]) == hash_leaf(b"only")


def test_two_leaf_root() -> None:
    expected = hash_node(hash_leaf(b"a"), hash_leaf(b"b"))
    assert merkle_root([b"a", b"b"]) == expected


def test_three_leaf_root_promotes_last_node() -> None:
    a, b, c = hash_leaf(b"a"), hash_leaf(b"b"), hash_leaf(b"c")
    expected = hash_node(hash_node(a, b), c)
    assert merkle_root([b"a", b"b", b"c"]) == expected


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33])
def test_root_matches_reference_for_many_sizes(n: int) -> None:
    leaves = _leaves(n)
    assert merkle_root(leaves) == _ref_root(leaves)


def test_root_is_deterministic() -> None:
    assert merkle_root(_leaves(10)) == merkle_root(_leaves(10))


def test_root_depends_on_leaf_order() -> None:
    assert merkle_root([b"a", b"b"]) != merkle_root([b"b", b"a"])


def test_root_changes_when_leaf_changes() -> None:
    base = _leaves(5)
    changed = list(base)
    changed[2] = b"tampered"
    assert merkle_root(base) != merkle_root(changed)


def test_root_does_not_duplicate_odd_leaf() -> None:
    # Duplicating the last leaf (Bitcoin style) would give the same root for
    # [a, b, c] and [a, b, c, c]; this implementation must not.
    assert merkle_root([b"a", b"b", b"c"]) != merkle_root([b"a", b"b", b"c", b"c"])


def test_root_accepts_tuple_and_empty_leaf_bytes() -> None:
    assert merkle_root((b"", b"x")) == merkle_root([b"", b"x"])


def test_root_rejects_empty_sequence() -> None:
    with pytest.raises(ValueError):
        merkle_root([])


def test_root_rejects_non_sequence_and_bytes_like_inputs() -> None:
    with pytest.raises(TypeError):
        merkle_root(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        merkle_root(b"abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        merkle_root("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        merkle_root(bytearray(b"abc"))  # type: ignore[arg-type]


def test_root_rejects_non_bytes_leaf() -> None:
    with pytest.raises(TypeError):
        merkle_root([b"a", "b"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        merkle_root([None])  # type: ignore[list-item]


# --- proof generation -------------------------------------------------------


def test_single_leaf_proof_is_empty_and_verifies() -> None:
    leaves = [b"solo"]
    proof = generate_proof(leaves, 0)
    assert proof == []
    assert verify_proof(b"solo", proof, merkle_root(leaves))


def test_two_leaf_proofs() -> None:
    leaves = [b"a", b"b"]
    root = merkle_root(leaves)
    assert generate_proof(leaves, 0) == [ProofStep(hash_leaf(b"b"), False)]
    assert generate_proof(leaves, 1) == [ProofStep(hash_leaf(b"a"), True)]
    assert verify_proof(b"a", generate_proof(leaves, 0), root)
    assert verify_proof(b"b", generate_proof(leaves, 1), root)


def test_last_leaf_of_odd_count_has_shorter_proof() -> None:
    leaves = [b"a", b"b", b"c"]
    proof = generate_proof(leaves, 2)
    # Leaf c is promoted at level 0, so only the level-1 step remains.
    assert proof == [ProofStep(hash_node(hash_leaf(b"a"), hash_leaf(b"b")), True)]
    assert verify_proof(b"c", proof, merkle_root(leaves))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 31, 32, 33])
def test_every_leaf_verifies_for_many_sizes(n: int) -> None:
    leaves = _leaves(n)
    root = merkle_root(leaves)
    for index, leaf in enumerate(leaves):
        assert verify_proof(leaf, generate_proof(leaves, index), root), index


def test_proof_generation_is_deterministic() -> None:
    leaves = _leaves(9)
    assert generate_proof(leaves, 4) == generate_proof(leaves, 4)


def test_proof_steps_have_digest_sized_siblings() -> None:
    leaves = _leaves(11)
    for index in range(len(leaves)):
        for step in generate_proof(leaves, index):
            assert len(step.sibling) == DIGEST_SIZE
            assert isinstance(step.sibling_is_left, bool)


def test_generate_proof_accepts_tuple() -> None:
    leaves = _leaves(4)
    assert generate_proof(tuple(leaves), 2) == generate_proof(leaves, 2)


@pytest.mark.parametrize("index", [-1, 3, 4, 100])
def test_generate_proof_out_of_range_raises(index: int) -> None:
    with pytest.raises(ValueError):
        generate_proof([b"a", b"b", b"c"], index)


def test_generate_proof_empty_leaves_raises() -> None:
    with pytest.raises(ValueError):
        generate_proof([], 0)


@pytest.mark.parametrize("index", [1.0, "0", None, True, False])
def test_generate_proof_rejects_non_int_index(index: object) -> None:
    with pytest.raises(TypeError):
        generate_proof([b"a", b"b"], index)  # type: ignore[arg-type]


def test_generate_proof_rejects_invalid_leaves() -> None:
    with pytest.raises(TypeError):
        generate_proof(b"ab", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate_proof(["a"], 0)  # type: ignore[list-item]


# --- proof verification -----------------------------------------------------


def test_verify_rejects_wrong_leaf() -> None:
    leaves = _leaves(6)
    root = merkle_root(leaves)
    assert not verify_proof(b"forged", generate_proof(leaves, 2), root)


def test_verify_rejects_wrong_index_proof() -> None:
    leaves = _leaves(6)
    root = merkle_root(leaves)
    assert not verify_proof(leaves[1], generate_proof(leaves, 2), root)


def test_verify_rejects_wrong_root() -> None:
    leaves = _leaves(4)
    other_root = merkle_root(_leaves(5))
    assert not verify_proof(leaves[0], generate_proof(leaves, 0), other_root)


def test_verify_rejects_flipped_side() -> None:
    leaves = _leaves(4)
    root = merkle_root(leaves)
    proof = generate_proof(leaves, 0)
    flipped = [replace(proof[0], sibling_is_left=not proof[0].sibling_is_left)]
    flipped += proof[1:]
    assert not verify_proof(leaves[0], flipped, root)


def test_verify_rejects_tampered_sibling() -> None:
    leaves = _leaves(4)
    root = merkle_root(leaves)
    proof = generate_proof(leaves, 3)
    bad = [replace(proof[0], sibling=b"\x00" * DIGEST_SIZE), proof[1]]
    assert not verify_proof(leaves[3], bad, root)


def test_verify_rejects_truncated_and_extended_proof() -> None:
    leaves = _leaves(8)
    root = merkle_root(leaves)
    proof = generate_proof(leaves, 5)
    assert not verify_proof(leaves[5], proof[:-1], root)
    extra = proof + [ProofStep(b"\x01" * DIGEST_SIZE, False)]
    assert not verify_proof(leaves[5], extra, root)


def test_verify_empty_proof_for_multi_leaf_tree_fails() -> None:
    leaves = _leaves(2)
    assert not verify_proof(leaves[0], [], merkle_root(leaves))


def test_verify_accepts_tuple_proof() -> None:
    leaves = _leaves(5)
    root = merkle_root(leaves)
    assert verify_proof(leaves[4], tuple(generate_proof(leaves, 4)), root)


def test_verify_rejects_non_bytes_leaf_and_root() -> None:
    leaves = _leaves(2)
    root = merkle_root(leaves)
    proof = generate_proof(leaves, 0)
    with pytest.raises(TypeError):
        verify_proof("leaf-0", proof, root)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(leaves[0], proof, root.hex())  # type: ignore[arg-type]


def test_verify_rejects_bad_root_length() -> None:
    leaves = _leaves(2)
    with pytest.raises(ValueError):
        verify_proof(leaves[0], generate_proof(leaves, 0), b"short")


def test_verify_rejects_non_sequence_proof() -> None:
    root = merkle_root([b"a"])
    with pytest.raises(TypeError):
        verify_proof(b"a", None, root)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(b"a", b"xx", root)  # type: ignore[arg-type]


def test_verify_rejects_non_proofstep_items() -> None:
    root = merkle_root([b"a", b"b"])
    with pytest.raises(TypeError):
        verify_proof(b"a", [(hash_leaf(b"b"), False)], root)  # type: ignore[list-item]


def test_verify_rejects_malformed_step_fields() -> None:
    root = merkle_root([b"a", b"b"])
    with pytest.raises(ValueError):
        verify_proof(b"a", [ProofStep(b"short", False)], root)
    with pytest.raises(TypeError):
        verify_proof(b"a", [ProofStep("x" * DIGEST_SIZE, False)], root)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(b"a", [ProofStep(hash_leaf(b"b"), 0)], root)  # type: ignore[arg-type]


# --- dataclass ----------------------------------------------------------------


def test_proofstep_is_frozen_and_comparable() -> None:
    step = ProofStep(hash_leaf(b"x"), True)
    assert step == ProofStep(hash_leaf(b"x"), True)
    with pytest.raises(FrozenInstanceError):
        step.sibling_is_left = False  # type: ignore[misc]
