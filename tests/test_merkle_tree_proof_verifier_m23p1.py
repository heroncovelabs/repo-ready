import dataclasses
import hashlib
import unittest

from repo_ready.merkle_tree_proof_verifier_m23p1 import (
    DIGEST_SIZE,
    InclusionProof,
    MerkleTree,
    MerkleTreeError,
    build_tree,
    generate_proof,
    hash_leaf,
    hash_node,
    merkle_root,
    verify_proof,
)


def reference_root(leaves: list[bytes]) -> bytes:
    """RFC 6962 MTH: split at the largest power of two below the leaf count."""
    if len(leaves) == 1:
        return hashlib.sha256(b"\x00" + leaves[0]).digest()
    split = 1
    while split * 2 < len(leaves):
        split *= 2
    left = reference_root(leaves[:split])
    right = reference_root(leaves[split:])
    return hashlib.sha256(b"\x01" + left + right).digest()


def make_leaves(count: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(count)]


class HashingTests(unittest.TestCase):
    def test_leaf_hash_matches_rfc6962_empty_vector(self) -> None:
        self.assertEqual(
            hash_leaf(b"").hex(),
            "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
        )

    def test_leaf_and_node_hashes_are_domain_separated(self) -> None:
        a, b = hash_leaf(b"a"), hash_leaf(b"b")
        self.assertNotEqual(hash_leaf(a + b), hash_node(a, b))
        self.assertNotEqual(hash_leaf(b"a"), hashlib.sha256(b"a").digest())

    def test_hash_leaf_accepts_bytes_like(self) -> None:
        self.assertEqual(hash_leaf(bytearray(b"x")), hash_leaf(b"x"))
        self.assertEqual(hash_leaf(memoryview(b"x")), hash_leaf(b"x"))

    def test_hash_leaf_rejects_non_bytes(self) -> None:
        for value in ("text", 1, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                hash_leaf(value)  # type: ignore[arg-type]

    def test_hash_node_is_order_sensitive(self) -> None:
        a, b = hash_leaf(b"a"), hash_leaf(b"b")
        self.assertNotEqual(hash_node(a, b), hash_node(b, a))

    def test_hash_node_rejects_wrong_digest_size(self) -> None:
        good = hash_leaf(b"a")
        with self.assertRaises(MerkleTreeError):
            hash_node(good, b"short")
        with self.assertRaises(MerkleTreeError):
            hash_node(good + b"x", good)
        with self.assertRaises(TypeError):
            hash_node(good, "x" * DIGEST_SIZE)  # type: ignore[arg-type]


class BuildTreeTests(unittest.TestCase):
    def test_single_leaf_root_is_leaf_hash(self) -> None:
        tree = build_tree([b"only"])
        self.assertIsInstance(tree, MerkleTree)
        self.assertEqual(tree.root, hash_leaf(b"only"))
        self.assertEqual(tree.leaf_count, 1)
        self.assertEqual(len(tree.levels), 1)

    def test_two_leaves(self) -> None:
        self.assertEqual(
            merkle_root([b"a", b"b"]), hash_node(hash_leaf(b"a"), hash_leaf(b"b"))
        )

    def test_odd_level_promotes_last_node(self) -> None:
        a, b, c = (hash_leaf(x) for x in (b"a", b"b", b"c"))
        tree = build_tree([b"a", b"b", b"c"])
        self.assertEqual(tree.levels[1], (hash_node(a, b), c))
        self.assertEqual(tree.root, hash_node(hash_node(a, b), c))

    def test_root_matches_reference_for_many_sizes(self) -> None:
        for count in range(1, 34):
            leaves = make_leaves(count)
            with self.subTest(count=count):
                self.assertEqual(merkle_root(leaves), reference_root(leaves))

    def test_known_root_vector_is_stable(self) -> None:
        leaves = make_leaves(5)
        self.assertEqual(
            merkle_root(leaves).hex(),
            "00d21829a5503145348abcf712513eacf2a274211ad83e970202bb5b6d80b286",
        )
        self.assertEqual(build_tree(leaves), build_tree(tuple(leaves)))

    def test_leaf_order_changes_root(self) -> None:
        self.assertNotEqual(merkle_root([b"a", b"b"]), merkle_root([b"b", b"a"]))

    def test_no_duplicate_last_leaf_collision(self) -> None:
        self.assertNotEqual(merkle_root([b"a", b"b", b"c"]), merkle_root([b"a", b"b", b"c", b"c"]))

    def test_empty_leaves_allowed_as_values(self) -> None:
        self.assertEqual(merkle_root([b"", b""]), reference_root([b"", b""]))

    def test_tree_is_immutable(self) -> None:
        tree = build_tree([b"a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            tree.levels = ()  # type: ignore[misc]

    def test_rejects_empty_leaf_list(self) -> None:
        with self.assertRaises(MerkleTreeError):
            build_tree([])

    def test_rejects_non_sequence_or_scalar_input(self) -> None:
        for value in (b"abc", "abc", None, 3, iter([b"a"]), {b"a"}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                build_tree(value)  # type: ignore[arg-type]

    def test_rejects_non_bytes_leaf(self) -> None:
        with self.assertRaises(TypeError):
            build_tree([b"a", "b"])  # type: ignore[list-item]


class ProofTests(unittest.TestCase):
    def test_every_leaf_verifies_for_many_sizes(self) -> None:
        for count in range(1, 34):
            leaves = make_leaves(count)
            tree = build_tree(leaves)
            for index, leaf in enumerate(leaves):
                with self.subTest(count=count, index=index):
                    proof = generate_proof(tree, index)
                    self.assertTrue(verify_proof(leaf, proof, tree.root))

    def test_single_leaf_proof_is_empty(self) -> None:
        tree = build_tree([b"only"])
        proof = generate_proof(tree, 0)
        self.assertEqual(proof, InclusionProof(leaf_index=0, leaf_count=1, siblings=()))
        self.assertTrue(verify_proof(b"only", proof, tree.root))

    def test_proof_contents_for_three_leaves(self) -> None:
        a, b, c = (hash_leaf(x) for x in (b"a", b"b", b"c"))
        tree = build_tree([b"a", b"b", b"c"])
        self.assertEqual(generate_proof(tree, 0).siblings, (b, c))
        self.assertEqual(generate_proof(tree, 1).siblings, (a, c))
        self.assertEqual(generate_proof(tree, 2).siblings, (hash_node(a, b),))

    def test_proof_generation_is_deterministic(self) -> None:
        leaves = make_leaves(7)
        first = generate_proof(build_tree(leaves), 4)
        second = generate_proof(build_tree(leaves), 4)
        self.assertEqual(first, second)

    def test_wrong_leaf_fails(self) -> None:
        tree = build_tree(make_leaves(6))
        proof = generate_proof(tree, 2)
        self.assertFalse(verify_proof(b"leaf-3", proof, tree.root))
        self.assertFalse(verify_proof(b"forged", proof, tree.root))

    def test_wrong_root_fails(self) -> None:
        leaves = make_leaves(6)
        proof = generate_proof(build_tree(leaves), 2)
        self.assertFalse(verify_proof(leaves[2], proof, merkle_root(make_leaves(7))))

    def test_tampered_sibling_fails(self) -> None:
        leaves = make_leaves(8)
        tree = build_tree(leaves)
        proof = generate_proof(tree, 5)
        for position in range(len(proof.siblings)):
            siblings = list(proof.siblings)
            siblings[position] = bytes(b ^ 0xFF for b in siblings[position])
            tampered = dataclasses.replace(proof, siblings=tuple(siblings))
            with self.subTest(position=position):
                self.assertFalse(verify_proof(leaves[5], tampered, tree.root))

    def test_wrong_index_fails(self) -> None:
        leaves = make_leaves(8)
        tree = build_tree(leaves)
        proof = dataclasses.replace(generate_proof(tree, 2), leaf_index=3)
        self.assertFalse(verify_proof(leaves[2], proof, tree.root))

    def test_wrong_leaf_count_fails(self) -> None:
        leaves = make_leaves(5)
        tree = build_tree(leaves)
        proof = dataclasses.replace(generate_proof(tree, 4), leaf_count=6)
        self.assertFalse(verify_proof(leaves[4], proof, tree.root))

    def test_extra_or_missing_siblings_fail(self) -> None:
        leaves = make_leaves(4)
        tree = build_tree(leaves)
        proof = generate_proof(tree, 1)
        extra = dataclasses.replace(proof, siblings=proof.siblings + (tree.root,))
        missing = dataclasses.replace(proof, siblings=proof.siblings[:-1])
        self.assertFalse(verify_proof(leaves[1], extra, tree.root))
        self.assertFalse(verify_proof(leaves[1], missing, tree.root))

    def test_inner_node_hash_cannot_masquerade_as_leaf(self) -> None:
        leaves = make_leaves(4)
        tree = build_tree(leaves)
        inner = hash_node(tree.levels[0][0], tree.levels[0][1])
        proof = InclusionProof(leaf_index=0, leaf_count=2, siblings=(tree.levels[1][1],))
        self.assertFalse(verify_proof(inner, proof, tree.root))

    def test_generate_proof_rejects_bad_index(self) -> None:
        tree = build_tree(make_leaves(3))
        for index in (-1, 3, 10):
            with self.subTest(index=index), self.assertRaises(MerkleTreeError):
                generate_proof(tree, index)
        for index in (True, 1.0, "0"):
            with self.subTest(index=index), self.assertRaises(TypeError):
                generate_proof(tree, index)  # type: ignore[arg-type]

    def test_generate_proof_rejects_non_tree(self) -> None:
        with self.assertRaises(TypeError):
            generate_proof([b"a"], 0)  # type: ignore[arg-type]

    def test_verify_rejects_malformed_inputs(self) -> None:
        tree = build_tree([b"a", b"b"])
        proof = generate_proof(tree, 0)
        with self.assertRaises(TypeError):
            verify_proof(b"a", (0, 2, ()), tree.root)  # type: ignore[arg-type]
        with self.assertRaises(MerkleTreeError):
            verify_proof(b"a", proof, tree.root[:-1])
        with self.assertRaises(TypeError):
            verify_proof(b"a", proof, tree.root.hex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_proof("a", proof, tree.root)  # type: ignore[arg-type]


class InclusionProofValidationTests(unittest.TestCase):
    def test_rejects_out_of_range_index_and_count(self) -> None:
        for index, count in ((0, 0), (-1, 3), (3, 3)):
            with self.subTest(index=index, count=count), self.assertRaises(MerkleTreeError):
                InclusionProof(leaf_index=index, leaf_count=count, siblings=())

    def test_rejects_non_int_fields(self) -> None:
        with self.assertRaises(TypeError):
            InclusionProof(leaf_index=False, leaf_count=2, siblings=())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            InclusionProof(leaf_index=0, leaf_count="2", siblings=())  # type: ignore[arg-type]

    def test_rejects_bad_siblings(self) -> None:
        with self.assertRaises(TypeError):
            InclusionProof(leaf_index=0, leaf_count=2, siblings=[b"\x00" * 32])  # type: ignore[arg-type]
        with self.assertRaises(MerkleTreeError):
            InclusionProof(leaf_index=0, leaf_count=2, siblings=(b"\x00" * 31,))
        with self.assertRaises(TypeError):
            InclusionProof(leaf_index=0, leaf_count=2, siblings=("0" * 32,))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
