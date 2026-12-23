import hashlib

import pytest

from repo_ready.merkle_tree_proof_verifier_a23p1 import (
    HASH_SIZE,
    InclusionProof,
    MerkleError,
    MerkleTree,
    build_tree,
    generate_proof,
    leaf_hash,
    merkle_root,
    node_hash,
    verify_proof,
)

# Leaves and expected roots for prefixes of size 1..8, from the RFC 6962
# certificate-transparency reference test vectors.
RFC6962_LEAVES = [
    b"",
    b"\x00",
    b"\x10",
    b"\x20\x21",
    b"\x30\x31",
    b"\x40\x41\x42\x43",
    bytes(range(0x50, 0x58)),
    bytes(range(0x60, 0x70)),
]
RFC6962_ROOTS = [
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
]


def _leaves(count: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(count)]


# --- hashing primitives ---------------------------------------------------


def test_leaf_hash_uses_leaf_prefix() -> None:
    assert leaf_hash(b"abc") == hashlib.sha256(b"\x00abc").digest()
    assert len(leaf_hash(b"abc")) == HASH_SIZE == 32


def test_leaf_hash_accepts_bytearray() -> None:
    assert leaf_hash(bytearray(b"abc")) == leaf_hash(b"abc")


def test_node_hash_uses_node_prefix_and_order() -> None:
    left, right = leaf_hash(b"a"), leaf_hash(b"b")
    assert node_hash(left, right) == hashlib.sha256(b"\x01" + left + right).digest()
    assert node_hash(left, right) != node_hash(right, left)


def test_leaf_and_node_hashes_are_domain_separated() -> None:
    left, right = leaf_hash(b"a"), leaf_hash(b"b")
    assert leaf_hash(left + right) != node_hash(left, right)


@pytest.mark.parametrize("bad", ["abc", None, 7, memoryview(b"abc")])
def test_leaf_hash_rejects_non_bytes(bad: object) -> None:
    with pytest.raises(MerkleError, match="leaf must be bytes"):
        leaf_hash(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [b"", b"x" * 31, b"x" * 33, "x" * 32, bytearray(32)])
def test_node_hash_rejects_malformed_children(bad: object) -> None:
    good = leaf_hash(b"a")
    with pytest.raises(MerkleError, match="left must be a 32-byte hash"):
        node_hash(bad, good)  # type: ignore[arg-type]
    with pytest.raises(MerkleError, match="right must be a 32-byte hash"):
        node_hash(good, bad)  # type: ignore[arg-type]


# --- tree construction ----------------------------------------------------


@pytest.mark.parametrize("size", range(1, len(RFC6962_LEAVES) + 1))
def test_root_matches_rfc6962_vectors(size: int) -> None:
    assert merkle_root(RFC6962_LEAVES[:size]).hex() == RFC6962_ROOTS[size - 1]


def test_single_leaf_root_is_leaf_hash() -> None:
    tree = build_tree([b"only"])
    assert tree.root == leaf_hash(b"only")
    assert tree.leaf_count == 1
    assert tree.levels == ((leaf_hash(b"only"),),)


def test_two_leaf_root() -> None:
    assert merkle_root([b"a", b"b"]) == node_hash(leaf_hash(b"a"), leaf_hash(b"b"))


def test_odd_level_promotes_last_node_without_duplicating() -> None:
    a, b, c = (leaf_hash(x) for x in (b"a", b"b", b"c"))
    tree = build_tree([b"a", b"b", b"c"])
    assert tree.levels == ((a, b, c), (node_hash(a, b), c), (node_hash(node_hash(a, b), c),))
    assert tree.root != merkle_root([b"a", b"b", b"c", b"c"])


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 7, 8, 9, 16, 17])
def test_level_shapes(size: int) -> None:
    tree = build_tree(_leaves(size))
    sizes = [len(level) for level in tree.levels]
    assert sizes[0] == size
    assert sizes[-1] == 1
    for lower, upper in zip(sizes, sizes[1:]):
        assert upper == (lower + 1) // 2


def test_build_is_deterministic_and_order_sensitive() -> None:
    leaves = _leaves(6)
    assert build_tree(leaves) == build_tree(list(leaves))
    assert merkle_root(tuple(leaves)) == merkle_root(leaves)
    assert merkle_root(leaves) != merkle_root(list(reversed(leaves)))


def test_any_leaf_change_changes_root() -> None:
    leaves = _leaves(5)
    root = merkle_root(leaves)
    for i in range(len(leaves)):
        changed = list(leaves)
        changed[i] = changed[i] + b"!"
        assert merkle_root(changed) != root


def test_duplicate_leaves_are_allowed() -> None:
    tree = build_tree([b"x", b"x"])
    assert tree.root == node_hash(leaf_hash(b"x"), leaf_hash(b"x"))


def test_build_tree_rejects_empty() -> None:
    with pytest.raises(MerkleError, match="no leaves"):
        build_tree([])


@pytest.mark.parametrize("bad", [b"abc", bytearray(b"abc"), "abc", None, 3, {b"a"}])
def test_build_tree_rejects_non_sequence(bad: object) -> None:
    with pytest.raises(MerkleError, match="sequence of bytes"):
        build_tree(bad)  # type: ignore[arg-type]


def test_build_tree_rejects_non_bytes_leaf() -> None:
    with pytest.raises(MerkleError, match=r"leaves\[1\] must be bytes"):
        build_tree([b"a", "b", b"c"])  # type: ignore[list-item]


def test_merkle_error_is_value_error() -> None:
    assert issubclass(MerkleError, ValueError)


# --- proof generation and verification ------------------------------------


@pytest.mark.parametrize("size", range(1, 18))
def test_every_leaf_proof_verifies(size: int) -> None:
    leaves = _leaves(size)
    tree = build_tree(leaves)
    for index, leaf in enumerate(leaves):
        proof = generate_proof(tree, index)
        assert proof.leaf_index == index
        assert proof.leaf_count == size
        assert verify_proof(leaf, proof, tree.root)


@pytest.mark.parametrize("size", range(1, len(RFC6962_LEAVES) + 1))
def test_proofs_verify_against_rfc6962_roots(size: int) -> None:
    leaves = RFC6962_LEAVES[:size]
    root = bytes.fromhex(RFC6962_ROOTS[size - 1])
    tree = build_tree(leaves)
    for index, leaf in enumerate(leaves):
        assert verify_proof(leaf, generate_proof(tree, index), root)


def test_single_leaf_proof_is_empty() -> None:
    tree = build_tree([b"only"])
    proof = generate_proof(tree, 0)
    assert proof.siblings == ()
    assert verify_proof(b"only", proof, tree.root)


def test_proof_contents_for_three_leaves() -> None:
    a, b, c = (leaf_hash(x) for x in (b"a", b"b", b"c"))
    tree = build_tree([b"a", b"b", b"c"])
    assert generate_proof(tree, 0).siblings == (b, c)
    assert generate_proof(tree, 1).siblings == (a, c)
    # The promoted last leaf skips the level where it has no sibling.
    assert generate_proof(tree, 2).siblings == (node_hash(a, b),)


def test_proof_generation_is_deterministic() -> None:
    tree = build_tree(_leaves(9))
    assert generate_proof(tree, 4) == generate_proof(build_tree(_leaves(9)), 4)


def test_verify_rejects_wrong_leaf() -> None:
    tree = build_tree(_leaves(6))
    assert not verify_proof(b"intruder", generate_proof(tree, 2), tree.root)


def test_verify_rejects_wrong_root() -> None:
    tree = build_tree(_leaves(6))
    other_root = merkle_root(_leaves(7))
    assert not verify_proof(b"leaf-2", generate_proof(tree, 2), other_root)


def test_verify_rejects_proof_for_other_position() -> None:
    leaves = _leaves(8)
    tree = build_tree(leaves)
    proof = generate_proof(tree, 3)
    moved = InclusionProof(leaf_index=2, leaf_count=8, siblings=proof.siblings)
    assert not verify_proof(leaves[3], moved, tree.root)
    assert not verify_proof(leaves[2], moved, tree.root)


def test_verify_rejects_wrong_leaf_count() -> None:
    leaves = _leaves(5)
    tree = build_tree(leaves)
    proof = generate_proof(tree, 4)
    resized = InclusionProof(leaf_index=4, leaf_count=6, siblings=proof.siblings)
    assert not verify_proof(leaves[4], resized, tree.root)


def test_verify_rejects_tampered_sibling() -> None:
    leaves = _leaves(7)
    tree = build_tree(leaves)
    proof = generate_proof(tree, 1)
    for position in range(len(proof.siblings)):
        siblings = list(proof.siblings)
        siblings[position] = bytes([siblings[position][0] ^ 1]) + siblings[position][1:]
        tampered = InclusionProof(1, 7, tuple(siblings))
        assert not verify_proof(leaves[1], tampered, tree.root)


def test_verify_rejects_missing_and_extra_siblings() -> None:
    leaves = _leaves(4)
    tree = build_tree(leaves)
    proof = generate_proof(tree, 0)
    short = InclusionProof(0, 4, proof.siblings[:-1])
    long = InclusionProof(0, 4, proof.siblings + (tree.root,))
    assert not verify_proof(leaves[0], short, tree.root)
    assert not verify_proof(leaves[0], long, tree.root)


def test_verify_rejects_interior_node_as_leaf() -> None:
    leaves = _leaves(4)
    tree = build_tree(leaves)
    left_parent = tree.levels[1][0]
    forged = InclusionProof(0, 2, (tree.levels[1][1],))
    assert not verify_proof(left_parent, forged, tree.root)


@pytest.mark.parametrize("bad_index", [-1, 3, 100])
def test_generate_proof_rejects_out_of_range_index(bad_index: int) -> None:
    tree = build_tree(_leaves(3))
    with pytest.raises(MerkleError, match="out of range"):
        generate_proof(tree, bad_index)


@pytest.mark.parametrize("bad_index", [1.0, "0", True, None])
def test_generate_proof_rejects_non_int_index(bad_index: object) -> None:
    tree = build_tree(_leaves(3))
    with pytest.raises(MerkleError, match="leaf_index must be an int"):
        generate_proof(tree, bad_index)  # type: ignore[arg-type]


def test_generate_proof_rejects_non_tree() -> None:
    with pytest.raises(MerkleError, match="tree must be a MerkleTree"):
        generate_proof([b"a", b"b"], 0)  # type: ignore[arg-type]


def test_merkle_tree_type_is_exported() -> None:
    assert isinstance(build_tree([b"a"]), MerkleTree)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"leaf_index": 0, "leaf_count": 0, "siblings": ()}, "leaf_count must be >= 1"),
        ({"leaf_index": 0, "leaf_count": "2", "siblings": ()}, "leaf_count must be an int"),
        ({"leaf_index": 2, "leaf_count": 2, "siblings": ()}, "out of range"),
        ({"leaf_index": -1, "leaf_count": 2, "siblings": ()}, "out of range"),
        ({"leaf_index": 0, "leaf_count": 2, "siblings": [b"x" * 32]}, "siblings must be a tuple"),
        ({"leaf_index": 0, "leaf_count": 2, "siblings": (b"short",)}, r"siblings\[0\]"),
    ],
)
def test_inclusion_proof_rejects_malformed_fields(kwargs: dict, message: str) -> None:
    with pytest.raises(MerkleError, match=message):
        InclusionProof(**kwargs)


def test_verify_rejects_malformed_arguments() -> None:
    tree = build_tree(_leaves(2))
    proof = generate_proof(tree, 0)
    with pytest.raises(MerkleError, match="leaf must be bytes"):
        verify_proof("leaf-0", proof, tree.root)  # type: ignore[arg-type]
    with pytest.raises(MerkleError, match="proof must be an InclusionProof"):
        verify_proof(b"leaf-0", proof.siblings, tree.root)  # type: ignore[arg-type]
    with pytest.raises(MerkleError, match="root must be a 32-byte hash"):
        verify_proof(b"leaf-0", proof, tree.root.hex())  # type: ignore[arg-type]
    with pytest.raises(MerkleError, match="root must be a 32-byte hash"):
        verify_proof(b"leaf-0", proof, tree.root[:-1])
