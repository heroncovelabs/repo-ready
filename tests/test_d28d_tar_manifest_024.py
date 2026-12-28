import unittest

from repo_ready.d28d_tar_manifest_024 import ManifestError, Member, validate_manifest


def codes(members, limit=100):
    return [i.code for i in validate_manifest(members, limit).issues]


class TarManifestTests(unittest.TestCase):
    def test_empty(self):
        r = validate_manifest([], 0)
        self.assertTrue(r.ok)
        self.assertEqual(r.total_size, 0)

    def test_clean(self):
        self.assertEqual(codes([Member("a/b", 10)]), [])

    def test_traversal_and_absolute(self):
        self.assertEqual(codes([Member("../x")]), ["traversal"])
        self.assertEqual(codes([Member("/x")]), ["absolute"])

    def test_symlink(self):
        self.assertEqual(codes([Member("l", 0, True)]), ["symlink"])

    def test_duplicate(self):
        self.assertEqual(codes([Member("a/b"), Member("./a//b")]), ["duplicate"])

    def test_budget_boundary(self):
        self.assertTrue(validate_manifest([Member("a", 5)], 5).ok)
        self.assertEqual(codes([Member("a", 6)], 5), ["size_budget"])

    def test_invalid(self):
        for bad in (Member(""), Member("a", -1)):
            with self.assertRaises(ManifestError):
                validate_manifest([bad], 1)
        with self.assertRaises(ManifestError):
            validate_manifest(["a"], 1)  # type: ignore[list-item]
        with self.assertRaises(ManifestError):
            validate_manifest([], -1)


if __name__ == "__main__":
    unittest.main()
