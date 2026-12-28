import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_066 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    compute_manifest,
    diff_manifests,
)


class TreeDigestTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"x") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def sha(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()


class ComputeManifestHappyPathTests(TreeDigestTestCase):
    def test_empty_directory_has_no_entries_and_stable_digest(self) -> None:
        manifest = compute_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest, compute_manifest(self.root))
        self.assertEqual(len(manifest.digest), 64)

    def test_entries_record_posix_relative_path_size_and_sha(self) -> None:
        self.write("a.txt", b"hello")
        self.write("sub/b.bin", b"")
        manifest = compute_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                FileEntry(path="a.txt", sha256=self.sha(b"hello"), size=5),
                FileEntry(path="sub/b.bin", sha256=self.sha(b""), size=0),
            ),
        )

    def test_entries_are_sorted_regardless_of_creation_order(self) -> None:
        self.write("z.txt")
        self.write("a/inner.txt")
        self.write("m.txt")
        paths = [entry.path for entry in compute_manifest(self.root).entries]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(paths, ["a/inner.txt", "m.txt", "z.txt"])

    def test_digest_is_independent_of_root_location(self) -> None:
        self.write("f.txt", b"same")
        other = Path(tempfile.mkdtemp())
        self.addCleanup(os.rmdir, other)
        (other / "f.txt").write_bytes(b"same")
        self.assertEqual(
            compute_manifest(self.root).digest,
            compute_manifest(other).digest,
        )
        os.remove(other / "f.txt")

    def test_digest_changes_when_content_changes(self) -> None:
        self.write("f.txt", b"one")
        first = compute_manifest(self.root).digest
        self.write("f.txt", b"two")
        self.assertNotEqual(first, compute_manifest(self.root).digest)

    def test_digest_changes_when_path_renamed(self) -> None:
        self.write("f.txt", b"same")
        first = compute_manifest(self.root).digest
        os.rename(self.root / "f.txt", self.root / "g.txt")
        self.assertNotEqual(first, compute_manifest(self.root).digest)

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"ab" * (1 << 17)
        self.write("big.bin", data)
        entry = compute_manifest(self.root).entries[0]
        self.assertEqual(entry.sha256, self.sha(data))
        self.assertEqual(entry.size, len(data))

    def test_accepts_str_and_pathlike_root(self) -> None:
        self.write("f.txt")
        self.assertEqual(
            compute_manifest(str(self.root)), compute_manifest(self.root)
        )

    def test_returns_typed_manifest(self) -> None:
        self.write("f.txt")
        manifest = compute_manifest(self.root)
        self.assertIsInstance(manifest, TreeManifest)
        self.assertIsInstance(manifest.entries, tuple)
        self.assertIsInstance(manifest.entries[0], FileEntry)


class ExcludeTests(TreeDigestTestCase):
    def test_exact_file_glob_excludes_file(self) -> None:
        self.write("keep.txt")
        self.write("skip.log")
        paths = [e.path for e in compute_manifest(self.root, ["skip.log"]).entries]
        self.assertEqual(paths, ["keep.txt"])

    def test_extension_glob_excludes_matching_files(self) -> None:
        self.write("a.pyc")
        self.write("b.py")
        paths = [e.path for e in compute_manifest(self.root, ["*.pyc"]).entries]
        self.assertEqual(paths, ["b.py"])

    def test_directory_glob_skips_whole_subtree(self) -> None:
        self.write("build/out/x.o")
        self.write("build/y.o")
        self.write("src/main.py")
        paths = [e.path for e in compute_manifest(self.root, ["build"]).entries]
        self.assertEqual(paths, ["src/main.py"])

    def test_nested_glob_excludes_only_that_prefix(self) -> None:
        self.write("docs/a.md")
        self.write("docs/img/b.png")
        self.write("other/docs/c.md")
        paths = [e.path for e in compute_manifest(self.root, ["docs/*"]).entries]
        self.assertEqual(paths, ["other/docs/c.md"])

    def test_multiple_globs_combine(self) -> None:
        self.write("a.pyc")
        self.write("tmp/b.txt")
        self.write("c.txt")
        paths = [
            e.path for e in compute_manifest(self.root, ("*.pyc", "tmp")).entries
        ]
        self.assertEqual(paths, ["c.txt"])

    def test_exclude_accepts_generator(self) -> None:
        self.write("a.pyc")
        self.write("b.txt")
        manifest = compute_manifest(self.root, (p for p in ["*.pyc"]))
        self.assertEqual([e.path for e in manifest.entries], ["b.txt"])

    def test_glob_matching_nothing_changes_nothing(self) -> None:
        self.write("a.txt")
        self.assertEqual(
            compute_manifest(self.root, ["nomatch*"]),
            compute_manifest(self.root),
        )

    def test_excluded_symlink_is_not_inspected(self) -> None:
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unsupported")
        self.write("a.txt")
        os.symlink("/nonexistent", self.root / "link.txt")
        manifest = compute_manifest(self.root, ["link.txt"])
        self.assertEqual([e.path for e in manifest.entries], ["a.txt"])


class SymlinkAndErrorTests(TreeDigestTestCase):
    def setUp(self) -> None:
        super().setUp()
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unsupported")

    def test_file_symlink_is_rejected(self) -> None:
        self.write("target.txt")
        os.symlink(self.root / "target.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symbolic links"):
            compute_manifest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        self.write("real/f.txt")
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "alias"):
            compute_manifest(self.root)

    def test_symlink_root_is_rejected(self) -> None:
        self.write("f.txt")
        link = Path(tempfile.mkdtemp()) / "link"
        os.symlink(self.root, link)
        self.addCleanup(os.remove, link)
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            compute_manifest(link)

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not an existing directory"):
            compute_manifest(self.root / "missing")

    def test_file_as_root_is_rejected(self) -> None:
        self.write("f.txt")
        with self.assertRaises(TreeDigestError):
            compute_manifest(self.root / "f.txt")

    def test_root_wrong_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_manifest(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_manifest(123)  # type: ignore[arg-type]

    def test_exclude_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_manifest(self.root, "*.pyc")  # type: ignore[arg-type]

    def test_exclude_none_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_manifest(self.root, None)  # type: ignore[arg-type]

    def test_exclude_non_str_entry_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_manifest(self.root, [1])  # type: ignore[list-item]

    def test_empty_glob_is_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "invalid exclude glob"):
            compute_manifest(self.root, [""])

    def test_glob_with_nul_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            compute_manifest(self.root, ["a\x00b"])

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(TreeDigestError, ValueError))


class DiffManifestsTests(TreeDigestTestCase):
    def test_identical_manifests_report_identical(self) -> None:
        self.write("a.txt")
        m = compute_manifest(self.root)
        diff = diff_manifests(m, m)
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.is_identical)

    def test_added_removed_changed_are_reported_sorted(self) -> None:
        self.write("keep.txt", b"1")
        self.write("gone_b.txt")
        self.write("gone_a.txt")
        self.write("changed.txt", b"old")
        before = compute_manifest(self.root)

        (self.root / "gone_a.txt").unlink()
        (self.root / "gone_b.txt").unlink()
        self.write("new_z.txt")
        self.write("new_a.txt")
        self.write("changed.txt", b"new-content")
        after = compute_manifest(self.root)

        diff = diff_manifests(before, after)
        self.assertEqual(diff.added, ("new_a.txt", "new_z.txt"))
        self.assertEqual(diff.removed, ("gone_a.txt", "gone_b.txt"))
        self.assertEqual(diff.changed, ("changed.txt",))
        self.assertFalse(diff.is_identical)

    def test_same_size_different_content_is_changed(self) -> None:
        self.write("f.txt", b"aa")
        before = compute_manifest(self.root)
        self.write("f.txt", b"bb")
        after = compute_manifest(self.root)
        self.assertEqual(diff_manifests(before, after).changed, ("f.txt",))

    def test_size_only_difference_is_changed(self) -> None:
        before = TreeManifest(
            entries=(FileEntry("f", "00", 1),), digest="d1"
        )
        after = TreeManifest(
            entries=(FileEntry("f", "00", 2),), digest="d2"
        )
        self.assertEqual(diff_manifests(before, after).changed, ("f",))

    def test_diff_against_empty_manifest(self) -> None:
        self.write("a.txt")
        self.write("b.txt")
        empty = compute_manifest(Path(tempfile.mkdtemp()))
        diff = diff_manifests(empty, compute_manifest(self.root))
        self.assertEqual(diff.added, ("a.txt", "b.txt"))
        self.assertEqual(diff.removed, ())

    def test_diff_wrong_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(None, None)  # type: ignore[arg-type]
        self.write("a.txt")
        m = compute_manifest(self.root)
        with self.assertRaises(TypeError):
            diff_manifests(m, "not a manifest")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
