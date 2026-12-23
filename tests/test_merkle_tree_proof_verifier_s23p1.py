import dataclasses
import hashlib
import unittest

from repo_ready.merkle_tree_proof_verifier_s23p1 import (
    InclusionProof,
    MerkleError,
    generate_inclusion_proof,
    hash_leaf,
    merkle_root,
    verify_inclusion_proof,
)


def sha(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def leaf(data: bytes) -> bytes:
    return sha(b"\x00" + data)


def node(left: bytes, right: bytes) -> bytes:
    return sha(b"\x01" + left + right)


def reference_root(leaves: list[bytes]) -> bytes:
    """RFC 6962 recursive definition, independent of the level-wise code."""
    if len(leaves) == 1:
        return leaf(leaves[0])
    split = 1
    while split * 2 < len(leaves):
        split *= 2
    return node(reference_root(leaves[:split]), reference_root(leaves[split:]))


def make_leaves(count: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(count)]


class TestRoot(unittest.TestCase):
    def test_empty_tree(self) -> None:
        self.assertEqual(
            merkle_root([]).hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )

    def test_single_empty_leaf_known_vector(self) -> None:
        self.assertEqual(
            merkle_root([b""]).hex(),
            "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
        )

    def test_hash_leaf_is_domain_separated(self) -> None:
        self.assertEqual(hash_leaf(b"a"), leaf(b"a"))
        self.assertNotEqual(hash_leaf(b"a"), sha(b"a"))

    def test_three_leaves_promote_last_node(self) -> None:
        expected = node(node(leaf(b"a"), leaf(b"b")), leaf(b"c"))
        self.assertEqual(merkle_root([b"a", b"b", b"c"]), expected)

    def test_matches_reference_for_many_sizes(self) -> None:
        for size in range(1, 34):
            with self.subTest(size=size):
                leaves = make_leaves(size)
                self.assertEqual(merkle_root(leaves), reference_root(leaves))

    def test_order_and_duplicates_matter(self) -> None:
        self.assertNotEqual(merkle_root([b"a", b"b"]), merkle_root([b"b", b"a"]))
        self.assertNotEqual(
            merkle_root([b"a", b"b", b"c"]), merkle_root([b"a", b"b", b"c", b"c"])
        )

    def test_interior_node_cannot_pose_as_leaf(self) -> None:
        forged = leaf(b"a") + leaf(b"b")
        self.assertNotEqual(merkle_root([forged]), merkle_root([b"a", b"b"]))

    def test_bytes_like_leaves_and_tuple_input(self) -> None:
        self.assertEqual(
            merkle_root((bytearray(b"a"), memoryview(b"b"))), merkle_root([b"a", b"b"])
        )


class TestProofs(unittest.TestCase):
    def test_every_leaf_round_trips(self) -> None:
        for size in range(1, 34):
            leaves = make_leaves(size)
            root = merkle_root(leaves)
            for index in range(size):
                with self.subTest(size=size, index=index):
                    proof = generate_inclusion_proof(leaves, index)
                    self.assertEqual((proof.leaf_index, proof.tree_size), (index, size))
                    self.assertTrue(verify_inclusion_proof(leaves[index], proof, root))

    def test_exact_siblings(self) -> None:
        leaves = [b"a", b"b", b"c", b"d", b"e"]
        ab = node(leaf(b"a"), leaf(b"b"))
        cd = node(leaf(b"c"), leaf(b"d"))
        self.assertEqual(
            generate_inclusion_proof(leaves, 2).siblings,
            (leaf(b"d"), ab, leaf(b"e")),
        )
        self.assertEqual(
            generate_inclusion_proof(leaves, 4).siblings, (node(ab, cd),)
        )

    def test_single_leaf_has_no_siblings(self) -> None:
        proof = generate_inclusion_proof([b"only"], 0)
        self.assertEqual(proof, InclusionProof(0, 1, ()))
        self.assertTrue(verify_inclusion_proof(b"only", proof, leaf(b"only")))

    def test_deterministic_and_frozen(self) -> None:
        leaves = make_leaves(7)
        proof = generate_inclusion_proof(leaves, 3)
        self.assertEqual(proof, generate_inclusion_proof(leaves, 3))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            proof.leaf_index = 0  # type: ignore[misc]


class TestRejectedProofs(unittest.TestCase):
    def setUp(self) -> None:
        self.leaves = make_leaves(6)
        self.root = merkle_root(self.leaves)
        self.proof = generate_inclusion_proof(self.leaves, 2)

    def assert_rejected(self, **changes: object) -> None:
        proof = dataclasses.replace(self.proof, **changes)
        self.assertFalse(verify_inclusion_proof(self.leaves[2], proof, self.root))

    def test_wrong_leaf(self) -> None:
        self.assertFalse(verify_inclusion_proof(b"other", self.proof, self.root))

    def test_wrong_root(self) -> None:
        self.assertFalse(
            verify_inclusion_proof(self.leaves[2], self.proof, bytes(32))
        )

    def test_wrong_index(self) -> None:
        self.assert_rejected(leaf_index=3)

    def test_tampered_sibling(self) -> None:
        self.assert_rejected(siblings=(bytes(32), *self.proof.siblings[1:]))

    def test_reordered_siblings(self) -> None:
        self.assert_rejected(siblings=self.proof.siblings[::-1])

    def test_missing_and_extra_siblings(self) -> None:
        self.assert_rejected(siblings=self.proof.siblings[:-1])
        self.assert_rejected(siblings=(*self.proof.siblings, bytes(32)))

    def test_size_that_changes_path_shape(self) -> None:
        self.assert_rejected(tree_size=3)
        self.assert_rejected(tree_size=20)


class TestInvalidInput(unittest.TestCase):
    def test_leaves_must_be_a_sequence(self) -> None:
        for bad in ("", "ab", b"", b"ab", bytearray(b"ab"), None,{b"a"}, iter([b"a"])):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merkle_root(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    generate_inclusion_proof(bad, 0)  # type: ignore[arg-type]

    def test_leaf_must_be_bytes(self) -> None:
        for bad in ("a", 1, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merkle_root([b"ok", bad])  # type: ignore[list-item]
                with self.assertRaises(TypeError):
                    hash_leaf(bad)  # type: ignore[arg-type]

    def test_index_out_of_range(self) -> None:
        for leaves, index in (([], 0), ([b"a"], 1), ([b"a"], -1)):
            with self.subTest(leaves=leaves, index=index):
                with self.assertRaises(MerkleError):
                    generate_inclusion_proof(leaves, index)

    def test_index_must_be_int(self) -> None:
        for bad in (True, 0.0, "0", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                generate_inclusion_proof([b"a", b"b"], bad)  # type: ignore[arg-type]

    def test_malformed_proof_fields(self) -> None:
        cases = (
            ((0, 0, ()), MerkleError),
            ((2, 2, ()), MerkleError),
            ((-1, 2, ()), MerkleError),
            ((0, 2, (b"short",)), MerkleError),
            ((0, 2.0, ()), TypeError),
            ((False, 2, ()), TypeError),
            ((0, 2, []), TypeError),
            ((0, 2, ("x" * 32,)), TypeError),
        )
        for args, error in cases:
            with self.subTest(args=args), self.assertRaises(error):
                InclusionProof(*args)  # type: ignore[arg-type]

    def test_verify_arguments(self) -> None:
        proof = InclusionProof(0, 1, ())
        with self.assertRaises(TypeError):
            verify_inclusion_proof(b"a", (0, 1, ()), bytes(32))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_inclusion_proof("a", proof, bytes(32))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_inclusion_proof(b"a", proof, "0" * 64)  # type: ignore[arg-type]
        with self.assertRaises(MerkleError):
            verify_inclusion_proof(b"a", proof, bytes(31))

    def test_merkle_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(MerkleError, ValueError))


if __name__ == "__main__":
    unittest.main()
