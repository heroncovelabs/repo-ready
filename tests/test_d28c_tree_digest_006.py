import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_006 import (
    Manifest,
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    build_manifest,
    diff_manifests,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BuildManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes = b"") -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def test_empty_directory_has_no_entries_and_stable_digest(self):
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, hashlib.sha256(b"").hexdigest())
        self.assertEqual(build_manifest(self.root), manifest)

    def test_records_files_and_directories_sorted(self):
        self._write("b/z.txt", b"zz")
        self._write("a.txt", b"hello")
        (self.root / "empty").mkdir()
        manifest = build_manifest(self.root)
        self.assertEqual(
            [e.path for e in manifest.entries], ["a.txt", "b", "b/z.txt", "empty"]
        )
        by_path = {e.path: e for e in manifest.entries}
        self.assertEqual(by_path["a.txt"], ManifestEntry("a.txt", "file", 5, _sha(b"hello")))
        self.assertEqual(by_path["b"], ManifestEntry("b", "dir", 0, None))
        self.assertEqual(by_path["empty"].kind, "dir")

    def test_digest_is_independent_of_creation_order(self):
        self._write("x/1", b"1")
        self._write("y/2", b"2")
        first = build_manifest(self.root).digest
        other = Path(tempfile.mkdtemp())
        try:
            (other / "y").mkdir()
            (other / "y" / "2").write_bytes(b"2")
            (other / "x").mkdir()
            (other / "x" / "1").write_bytes(b"1")
            self.assertEqual(build_manifest(other).digest, first)
        finally:
            for p in sorted(other.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            other.rmdir()

    def test_content_change_changes_digest(self):
        self._write("f", b"one")
        before = build_manifest(self.root).digest
        self._write("f", b"two")
        self.assertNotEqual(build_manifest(self.root).digest, before)

    def test_name_is_part_of_digest(self):
        self._write("a", b"same")
        before = build_manifest(self.root).digest
        (self.root / "a").rename(self.root / "b")
        self.assertNotEqual(build_manifest(self.root).digest, before)

    def test_directory_vs_file_with_same_name_differs(self):
        self._write("n", b"")
        as_file = build_manifest(self.root)
        (self.root / "n").unlink()
        (self.root / "n").mkdir()
        as_dir = build_manifest(self.root)
        self.assertNotEqual(as_file.digest, as_dir.digest)

    def test_large_file_is_hashed_in_chunks(self):
        data = os.urandom(3 * (1 << 16) + 7)
        self._write("big.bin", data)
        entry = build_manifest(self.root).entries[0]
        self.assertEqual(entry.size, len(data))
        self.assertEqual(entry.sha256, _sha(data))

    def test_accepts_str_path(self):
        self._write("f", b"x")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_exclude_glob_on_basename(self):
        self._write("keep.py", b"k")
        self._write("skip.pyc", b"s")
        self._write("sub/skip.pyc", b"s")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py", "sub"])

    def test_exclude_glob_on_relative_path(self):
        self._write("build/out.txt", b"o")
        self._write("src/build.txt", b"s")
        manifest = build_manifest(self.root, exclude=["build/*"])
        paths = [e.path for e in manifest.entries]
        self.assertIn("src/build.txt", paths)
        self.assertNotIn("build/out.txt", paths)
        self.assertIn("build", paths)

    def test_excluded_directory_is_pruned(self):
        self._write("cache/deep/file", b"d")
        manifest = build_manifest(self.root, exclude=["cache"])
        self.assertEqual(manifest.entries, ())

    def test_exclusion_changes_digest_only_by_removed_entries(self):
        self._write("a", b"a")
        self._write("tmp.log", b"t")
        full = build_manifest(self.root)
        partial = build_manifest(self.root, exclude=["*.log"])
        self.assertNotEqual(full.digest, partial.digest)
        self.assertEqual(partial, build_manifest(self._only_a_tree()))

    def _only_a_tree(self) -> Path:
        other = Path(tempfile.mkdtemp())
        (other / "a").write_bytes(b"a")
        self.addCleanup(lambda: (other / "a").unlink() or other.rmdir())
        return other

    def test_exclude_empty_iterable_is_allowed(self):
        self._write("f", b"x")
        self.assertEqual(build_manifest(self.root, exclude=()), build_manifest(self.root))

    def test_missing_root_rejected(self):
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "nope")

    def test_file_root_rejected(self):
        self._write("f", b"x")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "f")

    def test_symlink_root_rejected(self):
        target = self.root / "real"
        target.mkdir()
        link = self.root / "link"
        os.symlink(target, link, target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(link)

    def test_symlink_inside_tree_rejected(self):
        self._write("f", b"x")
        os.symlink(self.root / "f", self.root / "lnk")
        with self.assertRaises(TreeDigestError) as ctx:
            build_manifest(self.root)
        self.assertIn("lnk", str(ctx.exception))

    def test_symlink_to_directory_inside_tree_rejected(self):
        (self.root / "d").mkdir()
        os.symlink(self.root / "d", self.root / "dl", target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_symlink_matching_exclude_is_not_an_error(self):
        self._write("f", b"x")
        os.symlink(self.root / "f", self.root / "lnk")
        manifest = build_manifest(self.root, exclude=["lnk"])
        self.assertEqual([e.path for e in manifest.entries], ["f"])

    def test_root_wrong_type_raises_type_error(self):
        with self.assertRaises(TypeError):
            build_manifest(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_manifest(None)  # type: ignore[arg-type]

    def test_exclude_string_rejected_as_type_error(self):
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="*.py")  # type: ignore[arg-type]

    def test_exclude_non_str_rejected(self):
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=[1])  # type: ignore[list-item]

    def test_exclude_empty_pattern_rejected(self):
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=[""])

    def test_exclude_absolute_pattern_rejected(self):
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["/etc/*"])

    def test_exclude_parent_reference_rejected(self):
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["../x"])

    def test_exclude_backslash_rejected(self):
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["a\\b"])


class ManifestEntryTests(unittest.TestCase):
    def test_valid_file_and_dir(self):
        ManifestEntry("a", "file", 0, "0" * 64)
        ManifestEntry("a", "dir", 0, None)

    def test_invalid_path(self):
        with self.assertRaises(TreeDigestError):
            ManifestEntry("", "dir", 0, None)
        with self.assertRaises(TreeDigestError):
            ManifestEntry(3, "dir", 0, None)  # type: ignore[arg-type]

    def test_invalid_kind(self):
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "link", 0, "0" * 64)

    def test_invalid_size(self):
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "file", -1, "0" * 64)
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "file", True, "0" * 64)
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "file", 1.5, "0" * 64)  # type: ignore[arg-type]

    def test_file_needs_valid_sha(self):
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "file", 0, None)
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "file", 0, "abc")

    def test_dir_must_not_carry_hash_or_size(self):
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "dir", 0, "0" * 64)
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", "dir", 4, None)


class DiffManifestsTests(unittest.TestCase):
    def _manifest(self, *entries: ManifestEntry) -> Manifest:
        return Manifest(entries=tuple(entries), digest="")

    def test_identical_manifests_yield_empty_diff(self):
        m = self._manifest(ManifestEntry("a", "file", 1, "0" * 64))
        diff = diff_manifests(m, m)
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, ManifestDiff((), (), ()))

    def test_added_removed_modified_sorted(self):
        h1, h2 = "1" * 64, "2" * 64
        before = self._manifest(
            ManifestEntry("c", "file", 1, h1),
            ManifestEntry("b", "file", 1, h1),
            ManifestEntry("gone", "dir", 0, None),
        )
        after = self._manifest(
            ManifestEntry("c", "file", 1, h2),
            ManifestEntry("b", "file", 1, h1),
            ManifestEntry("z", "file", 0, h1),
            ManifestEntry("y", "dir", 0, None),
        )
        diff = diff_manifests(before, after)
        self.assertEqual(diff.added, ("y", "z"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("c",))
        self.assertFalse(diff.is_empty)

    def test_kind_change_is_modified(self):
        before = self._manifest(ManifestEntry("n", "file", 0, "0" * 64))
        after = self._manifest(ManifestEntry("n", "dir", 0, None))
        self.assertEqual(diff_manifests(before, after).modified, ("n",))

    def test_empty_manifests(self):
        self.assertTrue(diff_manifests(self._manifest(), self._manifest()).is_empty)

    def test_diff_of_real_trees(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            (Path(a) / "f").write_bytes(b"1")
            (Path(b) / "f").write_bytes(b"2")
            (Path(b) / "new").write_bytes(b"")
            diff = diff_manifests(build_manifest(a), build_manifest(b))
            self.assertEqual(diff.added, ("new",))
            self.assertEqual(diff.removed, ())
            self.assertEqual(diff.modified, ("f",))

    def test_non_manifest_inputs_rejected(self):
        m = Manifest(entries=(), digest="")
        with self.assertRaises(TypeError):
            diff_manifests(m, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_manifests("x", m)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
