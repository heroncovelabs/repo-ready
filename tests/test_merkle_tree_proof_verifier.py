import dataclasses
import hashlib
import unittest

from repo_ready.merkle_tree_proof_verifier import (
    HASH_SIZE,
    InclusionProof,
    MerkleError,
    build_proof,
    hash_leaf,
    hash_node,
    merkle_root,
    verify_proof,
)

# RFC 6962 reference leaves and roots used by the Certificate Transparency suites.
RFC_LEAVES = [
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
RFC_ROOTS = [
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
]


def make_leaves(count: int) -> list[bytes]:
    return [f"leaf-{i}".encode() for i in range(count)]


def flip_first_bit(value: bytes) -> bytes:
    return bytes([value[0] ^ 1]) + value[1:]


class TestHashing(unittest.TestCase):
    def test_leaf_and_node_hashes_are_domain_separated(self) -> None:
        self.assertEqual(hash_leaf(b"abc"), hashlib.sha256(b"\x00abc").digest())
        left, right = hash_leaf(b"a"), hash_leaf(b"b")
        self.assertEqual(
            hash_node(left, right), hashlib.sha256(b"\x01" + left + right).digest()
        )
        self.assertNotEqual(hash_leaf(left + right), hash_node(left, right))

    def test_hash_leaf_accepts_bytearray(self) -> None:
        self.assertEqual(hash_leaf(bytearray(b"xy")), hash_leaf(b"xy"))
        self.assertEqual(len(hash_leaf(b"")), HASH_SIZE)

    def test_hash_leaf_rejects_non_bytes(self) -> None:
        for bad in ("text", 1, None, [b"a"]):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                hash_leaf(bad)  # type: ignore[arg-type]

    def test_hash_node_rejects_bad_children(self) -> None:
        good = hash_leaf(b"a")
        for bad in (b"", b"short", good + b"x", bytearray(good), "a" * HASH_SIZE):
            with self.subTest(bad=bad):
                with self.assertRaises(MerkleError):
                    hash_node(bad, good)  # type: ignore[arg-type]
                with self.assertRaises(MerkleError):
                    hash_node(good, bad)  # type: ignore[arg-type]


class TestMerkleRoot(unittest.TestCase):
    def test_matches_rfc6962_reference_roots(self) -> None:
        for size, expected in enumerate(RFC_ROOTS, start=1):
            with self.subTest(size=size):
                self.assertEqual(merkle_root(RFC_LEAVES[:size]).hex(), expected)

    def test_empty_tree_root_is_hash_of_empty_string(self) -> None:
        self.assertEqual(merkle_root([]), hashlib.sha256(b"").digest())

    def test_single_leaf_root_is_leaf_hash(self) -> None:
        self.assertEqual(merkle_root([b"only"]), hash_leaf(b"only"))

    def test_unbalanced_tree_splits_at_largest_power_of_two(self) -> None:
        a, b, c = (hash_leaf(x) for x in (b"a", b"b", b"c"))
        self.assertEqual(merkle_root([b"a", b"b", b"c"]), hash_node(hash_node(a, b), c))

    def test_last_leaf_is_not_duplicated(self) -> None:
        self.assertNotEqual(merkle_root([b"a", b"b", b"c"]), merkle_root([b"a", b"b", b"c", b"c"]))

    def test_root_is_deterministic_and_order_sensitive(self) -> None:
        leaves = make_leaves(9)
        self.assertEqual(merkle_root(leaves), merkle_root(list(leaves)))
        self.assertEqual(merkle_root(leaves), merkle_root(tuple(leaves)))
        self.assertNotEqual(merkle_root(leaves), merkle_root(leaves[::-1]))

    def test_rejects_invalid_leaves(self) -> None:
        for bad in (b"abc", "abc", bytearray(b"abc"), None, 3, {b"a"}):
            with self.subTest(bad=bad), self.assertRaises(MerkleError):
                merkle_root(bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(MerkleError, r"leaves\[1\]"):
            merkle_root([b"a", "b"])  # type: ignore[list-item]


class TestBuildProof(unittest.TestCase):
    def test_single_leaf_proof_is_empty(self) -> None:
        proof = build_proof([b"only"], 0)
        self.assertEqual(proof, InclusionProof(leaf_index=0, tree_size=1, path=()))

    def test_proof_path_orders_siblings_from_leaf_to_root(self) -> None:
        a, b, c, d = (hash_leaf(x) for x in (b"a", b"b", b"c", b"d"))
        proof = build_proof([b"a", b"b", b"c", b"d"], 2)
        self.assertEqual(proof.path, (d, hash_node(a, b)))

    def test_proof_for_unbalanced_last_leaf_is_short(self) -> None:
        leaves = [b"a", b"b", b"c", b"d", b"e"]
        proof = build_proof(leaves, 4)
        self.assertEqual(proof.path, (merkle_root(leaves[:4]),))

    def test_proofs_are_deterministic(self) -> None:
        leaves = make_leaves(11)
        for index in range(len(leaves)):
            with self.subTest(index=index):
                self.assertEqual(build_proof(leaves, index), build_proof(leaves, index))

    def test_rejects_invalid_index(self) -> None:
        leaves = make_leaves(4)
        for bad in (-1, 4, 100):
            with self.subTest(bad=bad), self.assertRaisesRegex(MerkleError, "out of range"):
                build_proof(leaves, bad)
        for bad in (True, 1.0, "0", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(MerkleError, "must be an int"):
                build_proof(leaves, bad)  # type: ignore[arg-type]

    def test_rejects_empty_tree(self) -> None:
        with self.assertRaises(MerkleError):
            build_proof([], 0)

    def test_rejects_invalid_leaves(self) -> None:
        with self.assertRaises(MerkleError):
            build_proof("abc", 0)  # type: ignore[arg-type]
        with self.assertRaises(MerkleError):
            build_proof([b"a", 2], 0)  # type: ignore[list-item]


class TestVerifyProof(unittest.TestCase):
    def test_every_leaf_verifies_for_many_tree_sizes(self) -> None:
        for size in range(1, 34):
            leaves = make_leaves(size)
            root = merkle_root(leaves)
            for index, leaf in enumerate(leaves):
                with self.subTest(size=size, index=index):
                    proof = build_proof(leaves, index)
                    self.assertTrue(verify_proof(leaf, proof, root))

    def test_rfc_leaves_verify_against_reference_roots(self) -> None:
        for size, expected in enumerate(RFC_ROOTS, start=1):
            root = bytes.fromhex(expected)
            for index in range(size):
                with self.subTest(size=size, index=index):
                    proof = build_proof(RFC_LEAVES[:size], index)
                    self.assertTrue(verify_proof(RFC_LEAVES[index], proof, root))

    def test_bytearray_leaf_verifies(self) -> None:
        leaves = make_leaves(5)
        proof = build_proof(leaves, 3)
        self.assertTrue(verify_proof(bytearray(leaves[3]), proof, merkle_root(leaves)))

    def test_wrong_leaf_fails(self) -> None:
        leaves = make_leaves(7)
        proof = build_proof(leaves, 2)
        root = merkle_root(leaves)
        self.assertFalse(verify_proof(leaves[3], proof, root))
        self.assertFalse(verify_proof(b"", proof, root))

    def test_wrong_root_fails(self) -> None:
        leaves = make_leaves(7)
        proof = build_proof(leaves, 2)
        self.assertFalse(verify_proof(leaves[2], proof, flip_first_bit(merkle_root(leaves))))
        self.assertFalse(verify_proof(leaves[2], proof, merkle_root(leaves[:6])))

    def test_tampered_sibling_fails(self) -> None:
        leaves = make_leaves(13)
        root = merkle_root(leaves)
        proof = build_proof(leaves, 5)
        for position in range(len(proof.path)):
            path = list(proof.path)
            path[position] = flip_first_bit(path[position])
            tampered = dataclasses.replace(proof, path=tuple(path))
            with self.subTest(position=position):
                self.assertFalse(verify_proof(leaves[5], tampered, root))

    def test_wrong_index_or_size_fails(self) -> None:
        leaves = make_leaves(10)
        root = merkle_root(leaves)
        proof = build_proof(leaves, 4)
        self.assertFalse(verify_proof(leaves[4], dataclasses.replace(proof, leaf_index=5), root))
        self.assertFalse(verify_proof(leaves[4], dataclasses.replace(proof, tree_size=5), root))
        self.assertFalse(verify_proof(leaves[4], dataclasses.replace(proof, tree_size=6), root))

    def test_truncated_or_extended_path_fails(self) -> None:
        leaves = make_leaves(10)
        root = merkle_root(leaves)
        proof = build_proof(leaves, 4)
        truncated = dataclasses.replace(proof, path=proof.path[:-1])
        extended = dataclasses.replace(proof, path=proof.path + (root,))
        self.assertFalse(verify_proof(leaves[4], truncated, root))
        self.assertFalse(verify_proof(leaves[4], extended, root))
        single = InclusionProof(leaf_index=0, tree_size=1, path=(root,))
        self.assertFalse(verify_proof(b"x", single, hash_leaf(b"x")))

    def test_leaf_hash_cannot_pose_as_interior_node(self) -> None:
        leaves = make_leaves(4)
        root = merkle_root(leaves)
        inner = hash_node(hash_leaf(leaves[0]), hash_leaf(leaves[1]))
        forged = InclusionProof(leaf_index=0, tree_size=2, path=(merkle_root(leaves[2:]),))
        self.assertFalse(verify_proof(inner, forged, root))

    def test_rejects_invalid_arguments(self) -> None:
        leaves = make_leaves(3)
        root = merkle_root(leaves)
        proof = build_proof(leaves, 1)
        with self.assertRaises(MerkleError):
            verify_proof(leaves[1], (1, 3, proof.path), root)  # type: ignore[arg-type]
        for bad_root in (b"", root[:-1], root.hex(), None):
            with self.subTest(bad_root=bad_root), self.assertRaises(MerkleError):
                verify_proof(leaves[1], proof, bad_root)  # type: ignore[arg-type]
        with self.assertRaises(MerkleError):
            verify_proof("leaf-1", proof, root)  # type: ignore[arg-type]


class TestInclusionProofValidation(unittest.TestCase):
    def test_is_immutable(self) -> None:
        proof = build_proof(make_leaves(2), 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            proof.leaf_index = 1  # type: ignore[misc]

    def test_rejects_bad_fields(self) -> None:
        good = hash_leaf(b"a")
        cases = [
            dict(leaf_index=0, tree_size=0, path=()),
            dict(leaf_index=-1, tree_size=2, path=(good,)),
            dict(leaf_index=2, tree_size=2, path=(good,)),
            dict(leaf_index=True, tree_size=2, path=(good,)),
            dict(leaf_index=0, tree_size=2.0, path=(good,)),
            dict(leaf_index=0, tree_size=2, path=[good]),
            dict(leaf_index=0, tree_size=2, path=(good[:-1],)),
            dict(leaf_index=0, tree_size=2, path=(good.hex(),)),
        ]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(MerkleError):
                InclusionProof(**fields)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
