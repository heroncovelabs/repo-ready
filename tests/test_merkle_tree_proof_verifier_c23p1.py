from __future__ import annotations

import hashlib

import pytest

from repo_ready.merkle_tree_proof_verifier_c23p1 import (
    DIGEST_SIZE,
    MerkleTree,
    leaf_hash,
    merkle_root,
    node_hash,
    verify_proof,
)


def _leaves(n: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(n)]


def test_leaf_and_node_hash_are_domain_separated() -> None:
    assert leaf_hash(b"a") == hashlib.sha256(b"\x00a").digest()
    a, b = leaf_hash(b"a"), leaf_hash(b"b")
    assert node_hash(a, b) == hashlib.sha256(b"\x01" + a + b).digest()
    assert node_hash(a, b) != node_hash(b, a)
    assert len(leaf_hash(b"")) == DIGEST_SIZE


def test_single_leaf_root_is_leaf_hash_and_proof_is_empty() -> None:
    tree = MerkleTree([b"only"])
    assert tree.leaf_count == 1
    assert tree.root == leaf_hash(b"only")
    assert tree.proof(0) == []
    assert verify_proof(tree.root, b"only", 0, 1, [])


def test_two_leaf_root_matches_manual_computation() -> None:
    tree = MerkleTree([b"x", b"y"])
    assert tree.root == node_hash(leaf_hash(b"x"), leaf_hash(b"y"))
    assert tree.proof(0) == [leaf_hash(b"y")]
    assert tree.proof(1) == [leaf_hash(b"x")]


def test_three_leaves_promote_unpaired_node_without_duplication() -> None:
    l0, l1, l2 = (leaf_hash(x) for x in (b"a", b"b", b"c"))
    tree = MerkleTree([b"a", b"b", b"c"])
    expected_root = node_hash(node_hash(l0, l1), l2)
    assert tree.root == expected_root
    assert tree.proof(2) == [node_hash(l0, l1)]
    assert tree.proof(0) == [l1, l2]
    assert tree.proof(1) == [l0, l2]
    # Duplicating the odd leaf would give a different root.
    assert tree.root != node_hash(node_hash(l0, l1), node_hash(l2, l2))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33])
def test_every_leaf_proof_verifies_for_many_sizes(n: int) -> None:
    leaves = _leaves(n)
    tree = MerkleTree(leaves)
    assert tree.leaf_count == n
    for i, leaf in enumerate(leaves):
        proof = tree.proof(i)
        assert verify_proof(tree.root, leaf, i, n, proof), (n, i)


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_proof_rejects_wrong_leaf(n: int) -> None:
    tree = MerkleTree(_leaves(n))
    for i in range(n):
        assert not verify_proof(tree.root, b"tampered", i, n, tree.proof(i))


def test_proof_rejects_wrong_index() -> None:
    leaves = _leaves(4)
    tree = MerkleTree(leaves)
    proof = tree.proof(1)
    assert not verify_proof(tree.root, leaves[1], 0, 4, proof)
    assert not verify_proof(tree.root, leaves[1], 3, 4, proof)


def test_proof_rejects_wrong_leaf_count() -> None:
    leaves = _leaves(5)
    tree = MerkleTree(leaves)
    proof = tree.proof(4)
    assert not verify_proof(tree.root, leaves[4], 4, 8, proof)
    assert not verify_proof(tree.root, leaves[4], 4, 6, proof)


def test_proof_rejects_wrong_root() -> None:
    leaves = _leaves(4)
    tree = MerkleTree(leaves)
    other = MerkleTree(_leaves(3))
    assert not verify_proof(other.root, leaves[0], 0, 4, tree.proof(0))


def test_proof_rejects_tampered_sibling() -> None:
    leaves = _leaves(4)
    tree = MerkleTree(leaves)
    proof = tree.proof(2)
    bad = [b"\x00" * DIGEST_SIZE, proof[1]]
    assert not verify_proof(tree.root, leaves[2], 2, 4, bad)


def test_proof_rejects_wrong_length_proofs() -> None:
    leaves = _leaves(5)
    tree = MerkleTree(leaves)
    proof = tree.proof(0)
    assert not verify_proof(tree.root, leaves[0], 0, 5, proof[:-1])
    assert not verify_proof(tree.root, leaves[0], 0, 5, proof + [proof[0]])
    assert not verify_proof(tree.root, leaves[0], 0, 5, [])


def test_proof_rejects_wrong_size_sibling() -> None:
    leaves = _leaves(2)
    tree = MerkleTree(leaves)
    assert not verify_proof(tree.root, leaves[0], 0, 2, [b"short"])


def test_verify_accepts_proof_as_tuple() -> None:
    leaves = _leaves(3)
    tree = MerkleTree(leaves)
    assert verify_proof(tree.root, leaves[0], 0, 3, tuple(tree.proof(0)))


def test_tree_is_deterministic() -> None:
    a = MerkleTree(_leaves(7))
    b = MerkleTree(_leaves(7))
    assert a.root == b.root
    assert [a.proof(i) for i in range(7)] == [b.proof(i) for i in range(7)]


def test_order_matters() -> None:
    assert merkle_root([b"a", b"b"]) != merkle_root([b"b", b"a"])


def test_empty_leaf_bytes_are_valid_leaves() -> None:
    tree = MerkleTree([b"", b""])
    assert tree.root == node_hash(leaf_hash(b""), leaf_hash(b""))
    assert verify_proof(tree.root, b"", 1, 2, tree.proof(1))


def test_leaf_cannot_masquerade_as_interior_node() -> None:
    two = MerkleTree([b"a", b"b"])
    forged = MerkleTree([leaf_hash(b"a") + leaf_hash(b"b")])
    assert forged.root != two.root
    assert forged.root == leaf_hash(leaf_hash(b"a") + leaf_hash(b"b"))


def test_merkle_root_matches_tree_root() -> None:
    leaves = _leaves(6)
    assert merkle_root(leaves) == MerkleTree(leaves).root


def test_accepts_any_sequence_of_bytes() -> None:
    assert merkle_root(tuple(_leaves(3))) == merkle_root(_leaves(3))


def test_empty_leaves_rejected() -> None:
    with pytest.raises(ValueError):
        MerkleTree([])
    with pytest.raises(ValueError):
        merkle_root([])


@pytest.mark.parametrize("bad", [b"abc", "abc", bytearray(b"x"), memoryview(b"x")])
def test_leaves_must_be_a_list_not_a_single_value(bad: object) -> None:
    with pytest.raises(TypeError):
        MerkleTree(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["text", 1, None, bytearray(b"x")])
def test_non_bytes_leaf_rejected(bad: object) -> None:
    with pytest.raises(TypeError):
        MerkleTree([b"ok", bad])  # type: ignore[list-item]


def test_proof_index_errors() -> None:
    tree = MerkleTree(_leaves(3))
    with pytest.raises(IndexError):
        tree.proof(3)
    with pytest.raises(IndexError):
        tree.proof(-1)
    with pytest.raises(TypeError):
        tree.proof(1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tree.proof(True)  # type: ignore[arg-type]


def test_verify_argument_errors() -> None:
    leaves = _leaves(3)
    tree = MerkleTree(leaves)
    proof = tree.proof(0)
    with pytest.raises(TypeError):
        verify_proof("root", leaves[0], 0, 3, proof)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(tree.root, "leaf", 0, 3, proof)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(tree.root, leaves[0], 0, 3.0, proof)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(tree.root, leaves[0], 0, True, proof)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(tree.root, leaves[0], 0, 3, b"bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_proof(tree.root, leaves[0], 0, 3, [1, 2])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        verify_proof(tree.root[:5], leaves[0], 0, 3, proof)
    with pytest.raises(ValueError):
        verify_proof(tree.root, leaves[0], 0, 0, proof)
    with pytest.raises(IndexError):
        verify_proof(tree.root, leaves[0], 3, 3, proof)
    with pytest.raises(IndexError):
        verify_proof(tree.root, leaves[0], -1, 3, proof)


def test_hash_helper_type_errors() -> None:
    with pytest.raises(TypeError):
        leaf_hash("text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        node_hash(b"a", "b")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        node_hash(None, b"b")  # type: ignore[arg-type]
