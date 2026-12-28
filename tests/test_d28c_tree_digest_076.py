import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_076 import (
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    manifest_from_records,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class BuildManifestTests(TreeTestCase):
    def test_empty_directory_yields_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.render(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)
        self.assertEqual(manifest.total_size, 0)

    def test_entries_are_sorted_and_hashed(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/empty", b"")
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("a/empty", 0, EMPTY_SHA),
                ManifestEntry("a/z.txt", 3, sha(b"zed")),
                ManifestEntry("b.txt", 3, sha(b"bee")),
            ),
        )
        self.assertEqual(
            manifest.render(),
            f"{EMPTY_SHA}  0  a/empty\n{sha(b'zed')}  3  a/z.txt\n{sha(b'bee')}  3  b.txt\n",
        )
        self.assertEqual(manifest.digest, sha(manifest.render().encode()))
        self.assertEqual(manifest.total_size, 6)

    def test_large_file_spanning_chunks(self) -> None:
        data = b"x" * (1 << 17) + b"tail"
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry.size, len(data))
        self.assertEqual(entry.sha256, sha(data))

    def test_digest_is_deterministic_across_trees(self) -> None:
        self.write("x/1", b"one")
        self.write("y", b"two")
        with tempfile.TemporaryDirectory() as other:
            other_root = Path(other)
            (other_root / "y").write_bytes(b"two")
            (other_root / "x").mkdir()
            (other_root / "x" / "1").write_bytes(b"one")
            self.assertEqual(build_manifest(self.root).digest, build_manifest(other_root).digest)

    def test_empty_subdirectories_are_ignored(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_exclude_by_basename_prunes_directory(self) -> None:
        self.write("keep.py", b"k")
        self.write("__pycache__/keep.cpython.pyc", b"c")
        self.write("pkg/__pycache__/m.pyc", b"c")
        self.write("pkg/mod.pyc", b"c")
        manifest = build_manifest(self.root, exclude=["__pycache__", "*.pyc"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py"])

    def test_exclude_by_relative_path(self) -> None:
        self.write("build/out.txt", b"o")
        self.write("src/build/out.txt", b"o")
        manifest = build_manifest(self.root, exclude=("build/*",))
        self.assertEqual([e.path for e in manifest.entries], ["src/build/out.txt"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        manifest = build_manifest(self.root, exclude=["*.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.MD"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_to_file_is_rejected(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symlinks are not allowed: link.txt"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_to_directory_is_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "sub", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlinks"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_excluded_symlink_is_skipped(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        manifest = build_manifest(self.root, exclude=["link.txt"])
        self.assertEqual([e.path for e in manifest.entries], ["real.txt"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as other:
            link = Path(other) / "root-link"
            os.symlink(self.root, link, target_is_directory=True)
            with self.assertRaisesRegex(TreeDigestError, "root must not be a symlink"):
                build_manifest(link)

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")

    def test_file_root_is_rejected(self) -> None:
        path = self.write("file", b"f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(path)

    def test_non_path_root_is_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "root must be a path"):
            build_manifest(42)  # type: ignore[arg-type]

    def test_string_exclude_is_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a string"):
            build_manifest(self.root, exclude="*.pyc")

    def test_invalid_exclude_patterns_are_rejected(self) -> None:
        for bad in ([""], ["   "], [None], [b"*.pyc"]):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=bad)  # type: ignore[arg-type]


class ManifestEntryTests(unittest.TestCase):
    def test_valid_entry_line(self) -> None:
        entry = ManifestEntry("dir/file.txt", 0, EMPTY_SHA)
        self.assertEqual(entry.to_line(), f"{EMPTY_SHA}  0  dir/file.txt")

    def test_invalid_paths(self) -> None:
        for bad in ("", "/abs", "a/../b", "./a", "a/./b", "a//b", "a/", "a\\b", "a\x00b", "..", None, 3):
            with self.subTest(path=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(bad, 0, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_sizes(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(size=bad), self.assertRaises(TreeDigestError):
                ManifestEntry("a", bad, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for bad in ("", "0" * 63, "0" * 65, EMPTY_SHA.upper(), "g" * 64, None):
            with self.subTest(sha256=bad), self.assertRaises(TreeDigestError):
                ManifestEntry("a", 0, bad)  # type: ignore[arg-type]


class TreeManifestTests(unittest.TestCase):
    def test_entries_sorted_on_construction(self) -> None:
        b = ManifestEntry("b", 1, sha(b"b"))
        a = ManifestEntry("a", 1, sha(b"a"))
        self.assertEqual(TreeManifest((b, a)).entries, (a, b))
        self.assertEqual(TreeManifest((b, a)), TreeManifest((a, b)))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            TreeManifest((ManifestEntry("a", 0, EMPTY_SHA), ManifestEntry("a", 1, sha(b"x"))))

    def test_non_tuple_or_wrong_type_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            TreeManifest([ManifestEntry("a", 0, EMPTY_SHA)])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            TreeManifest(("a",))  # type: ignore[arg-type]


class ManifestFromRecordsTests(unittest.TestCase):
    def test_round_trip_and_empty(self) -> None:
        records = [
            {"path": "z", "size": 1, "sha256": sha(b"z")},
            {"path": "a", "size": 0, "sha256": EMPTY_SHA},
        ]
        manifest = manifest_from_records(records)
        self.assertEqual([e.path for e in manifest.entries], ["a", "z"])
        self.assertEqual(manifest_from_records([]), TreeManifest())

    def test_malformed_records(self) -> None:
        cases = [
            ["not a mapping"],
            [{"path": "a", "size": 0}],
            [{"path": "a", "size": 0, "sha256": EMPTY_SHA, "extra": 1}],
            [{"path": "a", "size": -5, "sha256": EMPTY_SHA}],
            [{"path": "/a", "size": 0, "sha256": EMPTY_SHA}],
            [{"path": "a", "size": 0, "sha256": "nope"}],
            [{"path": "a", "size": 0, "sha256": EMPTY_SHA}] * 2,
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(TreeDigestError):
                manifest_from_records(records)  # type: ignore[arg-type]

    def test_error_mentions_record_index(self) -> None:
        records = [
            {"path": "a", "size": 0, "sha256": EMPTY_SHA},
            {"path": "b", "size": "big", "sha256": EMPTY_SHA},
        ]
        with self.assertRaisesRegex(TreeDigestError, "record 1"):
            manifest_from_records(records)

    def test_non_iterable_of_mappings_rejected(self) -> None:
        for bad in ("abc", b"abc", {"path": "a", "size": 0, "sha256": EMPTY_SHA}):
            with self.subTest(records=bad), self.assertRaises(TreeDigestError):
                manifest_from_records(bad)  # type: ignore[arg-type]


class DiffManifestsTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_manifests(TreeManifest(), TreeManifest()).is_empty)
        manifest = manifest_from_records([{"path": "a", "size": 0, "sha256": EMPTY_SHA}])
        self.assertEqual(diff_manifests(manifest, manifest), ManifestDiff())

    def test_added_removed_changed_sorted(self) -> None:
        old = manifest_from_records(
            [
                {"path": "keep", "size": 1, "sha256": sha(b"k")},
                {"path": "gone", "size": 1, "sha256": sha(b"g")},
                {"path": "edit", "size": 1, "sha256": sha(b"e")},
                {"path": "grow", "size": 1, "sha256": sha(b"s")},
            ]
        )
        new = manifest_from_records(
            [
                {"path": "keep", "size": 1, "sha256": sha(b"k")},
                {"path": "edit", "size": 1, "sha256": sha(b"E")},
                {"path": "grow", "size": 2, "sha256": sha(b"s")},
                {"path": "new/b", "size": 0, "sha256": EMPTY_SHA},
                {"path": "new/a", "size": 0, "sha256": EMPTY_SHA},
            ]
        )
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("new/a", "new/b"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.changed, ("edit", "grow"))
        self.assertFalse(diff.is_empty)

    def test_diff_of_built_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"1")
            before = build_manifest(root)
            (root / "a.txt").write_bytes(b"2")
            (root / "b.txt").write_bytes(b"")
            after = build_manifest(root)
        self.assertEqual(diff_manifests(before, after), ManifestDiff(added=("b.txt",), changed=("a.txt",)))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(TreeManifest(), [])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            diff_manifests(None, TreeManifest())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
