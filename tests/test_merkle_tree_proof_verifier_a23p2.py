import dataclasses
import hashlib
import unittest

from repo_ready.merkle_tree_proof_verifier_a23p2 import (
    HASH_SIZE,
    InclusionProof,
    MerkleError,
    build_proof,
    hash_leaf,
    hash_node,
    merkle_root,
    root_from_proof,
    verify_proof,
)

# Leaves and expected roots from the RFC 6962 reference test vectors
# (certificate-transparency merkle_tree_test), keyed by tree size.
RFC6962_LEAVES = [
    bytes.fromhex(h)
    for h in (
        "",
        "00",
        "10",
        "2021",
        "3031",
        "40414243",
        "5051525354555657",
        "606162636465666768696a6b6c6d6e6f",
    )
]
RFC6962_ROOTS = {
    1: "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    2: "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    3: "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    4: "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    5: "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    6: "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    7: "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    8: "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
}


def _leaves(count: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(count)]


class TestHashing(unittest.TestCase):
    def test_leaf_hash_is_domain_separated(self) -> None:
        self.assertEqual(hash_leaf(b"abc"), hashlib.sha256(b"\x00abc").digest())
        self.assertNotEqual(hash_leaf(b"abc"), hashlib.sha256(b"abc").digest())

    def test_leaf_hash_accepts_bytearray(self) -> None:
        self.assertEqual(hash_leaf(bytearray(b"abc")), hash_leaf(b"abc"))

    def test_node_hash_is_domain_separated_and_ordered(self) -> None:
        a, b = hash_leaf(b"a"), hash_leaf(b"b")
        self.assertEqual(hash_node(a, b), hashlib.sha256(b"\x01" + a + b).digest())
        self.assertNotEqual(hash_node(a, b), hash_node(b, a))

    def test_rejects_non_bytes_leaf(self) -> None:
        for bad in ("abc", 1, None, [b"a"]):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                hash_leaf(bad)  # type: ignore[arg-type]

    def test_rejects_bad_child_hashes(self) -> None:
        good = hash_leaf(b"a")
        for bad in (b"", b"x" * (HASH_SIZE - 1), b"x" * (HASH_SIZE + 1), "x" * HASH_SIZE):
            with self.subTest(bad=bad):
                with self.assertRaises(MerkleError):
                    hash_node(bad, good)  # type: ignore[arg-type]
                with self.assertRaises(MerkleError):
                    hash_node(good, bad)  # type: ignore[arg-type]


class TestMerkleRoot(unittest.TestCase):
    def test_matches_rfc6962_vectors(self) -> None:
        for size, expected in RFC6962_ROOTS.items():
            with self.subTest(size=size):
                self.assertEqual(merkle_root(RFC6962_LEAVES[:size]).hex(), expected)

    def test_single_leaf_root_is_leaf_hash(self) -> None:
        self.assertEqual(merkle_root([b"only"]), hash_leaf(b"only"))

    def test_unbalanced_tree_shape(self) -> None:
        h = [hash_leaf(leaf) for leaf in _leaves(3)]
        self.assertEqual(merkle_root(_leaves(3)), hash_node(hash_node(h[0], h[1]), h[2]))

    def test_does_not_duplicate_odd_leaf(self) -> None:
        self.assertNotEqual(merkle_root(_leaves(3)), merkle_root(_leaves(3) + [b"leaf-2"]))

    def test_deterministic_and_order_sensitive(self) -> None:
        leaves = _leaves(10)
        self.assertEqual(merkle_root(leaves), merkle_root(list(leaves)))
        self.assertEqual(merkle_root(leaves), merkle_root(tuple(leaves)))
        self.assertNotEqual(merkle_root(leaves), merkle_root(list(reversed(leaves))))

    def test_rejects_empty_or_non_sequence(self) -> None:
        for bad in ([], (), b"abc", "abc", None, iter([b"a"]), {b"a"}):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                merkle_root(bad)  # type: ignore[arg-type]

    def test_rejects_non_bytes_member(self) -> None:
        with self.assertRaises(MerkleError):
            merkle_root([b"a", "b"])  # type: ignore[list-item]


class TestBuildProof(unittest.TestCase):
    def test_single_leaf_has_empty_proof(self) -> None:
        self.assertEqual(build_proof([b"x"], 0), InclusionProof(0, 1, ()))

    def test_known_paths_for_seven_leaves(self) -> None:
        leaves = _leaves(7)
        h = [hash_leaf(leaf) for leaf in leaves]
        n01, n23, n45 = hash_node(h[0], h[1]), hash_node(h[2], h[3]), hash_node(h[4], h[5])
        self.assertEqual(
            build_proof(leaves, 0).siblings,
            (h[1], n23, hash_node(n45, h[6])),
        )
        self.assertEqual(
            build_proof(leaves, 5).siblings,
            (h[4], h[6], hash_node(n01, n23)),
        )
        self.assertEqual(
            build_proof(leaves, 6).siblings,
            (n45, hash_node(n01, n23)),
        )

    def test_proof_length_tracks_tree_height(self) -> None:
        for size, index, expected in ((2, 0, 1), (4, 3, 2), (5, 4, 1), (8, 7, 3), (9, 0, 4)):
            with self.subTest(size=size, index=index):
                self.assertEqual(len(build_proof(_leaves(size), index).siblings), expected)

    def test_proof_is_deterministic(self) -> None:
        self.assertEqual(build_proof(_leaves(11), 6), build_proof(_leaves(11), 6))

    def test_to_dict_hex_encodes_siblings(self) -> None:
        proof = build_proof(_leaves(2), 0)
        self.assertEqual(
            proof.to_dict(),
            {"leaf_index": 0, "tree_size": 2, "siblings": [hash_leaf(b"leaf-1").hex()]},
        )

    def test_rejects_bad_index(self) -> None:
        for bad in (-1, 3, 10, True, 1.0, "0", None):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                build_proof(_leaves(3), bad)  # type: ignore[arg-type]

    def test_rejects_empty_leaves(self) -> None:
        with self.assertRaises(MerkleError):
            build_proof([], 0)


class TestInclusionProofValidation(unittest.TestCase):
    def test_rejects_bad_tree_size(self) -> None:
        for bad in (0, -1, True, 2.0, None):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                InclusionProof(0, bad, ())  # type: ignore[arg-type]

    def test_rejects_index_out_of_range(self) -> None:
        for bad in (-1, 4):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                InclusionProof(bad, 4, ())

    def test_rejects_bad_siblings(self) -> None:
        good = hash_leaf(b"a")
        for bad in ([good], (b"short",), (good, None), ("x" * HASH_SIZE,)):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                InclusionProof(0, 4, bad)  # type: ignore[arg-type]

    def test_is_immutable(self) -> None:
        proof = build_proof(_leaves(2), 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            proof.leaf_index = 1  # type: ignore[misc]


class TestVerifyProof(unittest.TestCase):
    def test_every_leaf_verifies_for_many_sizes(self) -> None:
        for size in range(1, 34):
            leaves = _leaves(size)
            root = merkle_root(leaves)
            for index in range(size):
                with self.subTest(size=size, index=index):
                    proof = build_proof(leaves, index)
                    self.assertTrue(verify_proof(leaves[index], proof, root))
                    self.assertEqual(root_from_proof(leaves[index], proof), root)

    def test_rfc6962_vector_leaves_verify(self) -> None:
        root = bytes.fromhex(RFC6962_ROOTS[8])
        for index, leaf in enumerate(RFC6962_LEAVES):
            with self.subTest(index=index):
                self.assertTrue(verify_proof(leaf, build_proof(RFC6962_LEAVES, index), root))

    def test_wrong_leaf_fails(self) -> None:
        leaves = _leaves(6)
        proof = build_proof(leaves, 2)
        self.assertFalse(verify_proof(leaves[3], proof, merkle_root(leaves)))
        self.assertFalse(verify_proof(b"forged", proof, merkle_root(leaves)))

    def test_wrong_root_fails(self) -> None:
        leaves = _leaves(6)
        proof = build_proof(leaves, 2)
        self.assertFalse(verify_proof(leaves[2], proof, merkle_root(_leaves(7))))

    def test_tampered_sibling_fails(self) -> None:
        leaves = _leaves(6)
        root = merkle_root(leaves)
        proof = build_proof(leaves, 1)
        for position in range(len(proof.siblings)):
            siblings = list(proof.siblings)
            siblings[position] = bytes(b ^ 0xFF for b in siblings[position])
            tampered = dataclasses.replace(proof, siblings=tuple(siblings))
            with self.subTest(position=position):
                self.assertFalse(verify_proof(leaves[1], tampered, root))

    def test_wrong_index_fails(self) -> None:
        leaves = _leaves(8)
        proof = build_proof(leaves, 2)
        moved = dataclasses.replace(proof, leaf_index=3)
        self.assertFalse(verify_proof(leaves[2], moved, merkle_root(leaves)))

    def test_interior_node_is_not_accepted_as_leaf(self) -> None:
        leaves = _leaves(4)
        h = [hash_leaf(leaf) for leaf in leaves]
        root = merkle_root(leaves)
        forged_leaf = h[0] + h[1]
        forged = InclusionProof(0, 2, (hash_node(h[2], h[3]),))
        self.assertFalse(verify_proof(forged_leaf, forged, root))

    def test_too_many_siblings_raises(self) -> None:
        leaves = _leaves(4)
        proof = build_proof(leaves, 0)
        padded = dataclasses.replace(proof, siblings=proof.siblings + (hash_leaf(b"x"),))
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], padded, merkle_root(leaves))

    def test_too_few_siblings_raises(self) -> None:
        leaves = _leaves(4)
        proof = build_proof(leaves, 0)
        truncated = dataclasses.replace(proof, siblings=proof.siblings[:-1])
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], truncated, merkle_root(leaves))

    def test_mismatched_tree_size_raises(self) -> None:
        leaves = _leaves(4)
        proof = dataclasses.replace(build_proof(leaves, 0), tree_size=16)
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], proof, merkle_root(leaves))

    def test_rejects_malformed_arguments(self) -> None:
        leaves = _leaves(2)
        proof = build_proof(leaves, 0)
        root = merkle_root(leaves)
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], proof, b"short")
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], proof, root.hex())  # type: ignore[arg-type]
        with self.assertRaises(MerkleError):
            verify_proof("leaf-0", proof, root)  # type: ignore[arg-type]
        with self.assertRaises(MerkleError):
            verify_proof(leaves[0], proof.to_dict(), root)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
