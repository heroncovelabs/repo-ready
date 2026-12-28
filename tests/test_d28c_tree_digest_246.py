import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_246 import (
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    manifest_from_records,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, relative: str, data: bytes = b"") -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class BuildManifestTests(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, EMPTY_SHA256)
        self.assertEqual(manifest.canonical_text(), "")

    def test_records_sorted_entries_and_canonical_digest(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a-b.txt", b"")
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("a-b.txt", 0, EMPTY_SHA256),
                ManifestEntry("a/z.txt", 3, sha(b"zed")),
                ManifestEntry("b.txt", 3, sha(b"bee")),
            ),
        )
        expected_text = (
            f"{EMPTY_SHA256} 0 a-b.txt\n"
            f"{sha(b'zed')} 3 a/z.txt\n"
            f"{sha(b'bee')} 3 b.txt\n"
        )
        self.assertEqual(manifest.canonical_text(), expected_text)
        self.assertEqual(manifest.digest, sha(expected_text.encode()))

    def test_digest_is_deterministic_and_content_sensitive(self) -> None:
        self.write("x/y.bin", b"\x00" * 70000)
        first = build_manifest(self.root)
        self.assertEqual(first, build_manifest(self.root))
        self.assertEqual(first.entries[0].size, 70000)
        self.write("x/y.bin", b"\x00" * 69999 + b"\x01")
        self.assertNotEqual(first.digest, build_manifest(self.root).digest)

    def test_empty_subdirectories_contribute_nothing(self) -> None:
        (self.root / "empty" / "deeper").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).digest, EMPTY_SHA256)

    def test_exclude_file_patterns(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/also.pyc", b"d")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py"])

    def test_exclude_directory_prunes_subtree(self) -> None:
        self.write("keep.txt")
        self.write(".git/HEAD", b"ref")
        os.symlink("HEAD", self.root / ".git" / "link")
        manifest = build_manifest(self.root, exclude=(".git",))
        self.assertEqual([e.path for e in manifest.entries], ["keep.txt"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("README.md")
        manifest = build_manifest(self.root, exclude=["readme.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.md"])

    def test_rejects_symlink_to_file(self) -> None:
        self.write("target.txt", b"t")
        os.symlink("target.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            build_manifest(self.root)

    def test_rejects_symlink_to_directory(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            build_manifest(self.root)

    def test_excluded_symlink_is_ignored(self) -> None:
        os.symlink("missing", self.root / "dangling")
        self.assertEqual(build_manifest(self.root, exclude=["dangling"]).entries, ())

    def test_rejects_symlink_root(self) -> None:
        link = self.root.parent / "root-link"
        os.symlink(self.root, link)
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            build_manifest(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_rejects_missing_or_file_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.root / "missing")
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.write("file.txt"))

    def test_rejects_bad_root_type(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(42)  # type: ignore[arg-type]

    def test_rejects_bad_exclude(self) -> None:
        for exclude in ("*.pyc", b"*.pyc", 5, [""], ["ok", None]):
            with self.subTest(exclude=exclude):
                with self.assertRaises(TreeDigestError):
                    build_manifest(self.root, exclude=exclude)  # type: ignore[arg-type]


class ManifestEntryTests(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        entry = ManifestEntry("a", 0, "0" * 64)
        self.assertEqual(entry.canonical_line(), f"{'0' * 64} 0 a\n")
        ManifestEntry("dir/sub/file name.txt", 2**63, "f" * 64)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", 7):
            with self.subTest(path=path):
                with self.assertRaises(TreeDigestError):
                    ManifestEntry(path, 0, EMPTY_SHA256)  # type: ignore[arg-type]

    def test_rejects_bad_sizes(self) -> None:
        for size in (-1, 1.0, True, "1", None):
            with self.subTest(size=size):
                with self.assertRaisesRegex(TreeDigestError, "size"):
                    ManifestEntry("a", size, EMPTY_SHA256)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest):
                with self.assertRaisesRegex(TreeDigestError, "sha256"):
                    ManifestEntry("a", 0, digest)  # type: ignore[arg-type]


class ManifestFromRecordsTests(TreeTestCase):
    def test_round_trips_built_manifest_in_any_order(self) -> None:
        self.write("b", b"2")
        self.write("a/c", b"13")
        built = build_manifest(self.root)
        records = [
            {"path": e.path, "size": e.size, "sha256": e.sha256}
            for e in reversed(built.entries)
        ]
        self.assertEqual(manifest_from_records(records), built)

    def test_empty_records(self) -> None:
        self.assertEqual(manifest_from_records([]), TreeManifest((), EMPTY_SHA256))

    def test_rejects_duplicate_paths(self) -> None:
        record = {"path": "a", "size": 0, "sha256": EMPTY_SHA256}
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            manifest_from_records([record, dict(record)])

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "size": 0, "sha256": EMPTY_SHA256}
        cases = [
            ["not a mapping"],
            [{"path": "a", "size": 0}],
            [{**good, "extra": 1}],
            [{**good, "size": -5}],
            [{**good, "sha256": "zz"}],
            [{**good, "path": "../a"}],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(TreeDigestError):
                    manifest_from_records(records)  # type: ignore[arg-type]

    def test_rejects_non_record_containers(self) -> None:
        for records in ("abc", b"abc", {"path": "a"}, 5, None):
            with self.subTest(records=records):
                with self.assertRaises(TreeDigestError):
                    manifest_from_records(records)  # type: ignore[arg-type]


class DiffManifestsTests(TreeTestCase):
    def test_identical_manifests(self) -> None:
        self.write("a", b"1")
        manifest = build_manifest(self.root)
        diff = diff_manifests(manifest, manifest)
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.is_empty)

    def test_reports_sorted_added_removed_changed(self) -> None:
        self.write("same", b"s")
        self.write("gone2", b"g")
        self.write("gone1", b"g")
        self.write("edit/b", b"old")
        self.write("edit/a", b"old")
        old = build_manifest(self.root)
        for name in ("gone1", "gone2"):
            (self.root / name).unlink()
        self.write("edit/b", b"new")
        self.write("edit/a", b"longer")
        self.write("new/z", b"")
        self.write("new/y", b"")
        diff = diff_manifests(old, build_manifest(self.root))
        self.assertEqual(diff.added, ("new/y", "new/z"))
        self.assertEqual(diff.removed, ("gone1", "gone2"))
        self.assertEqual(diff.changed, ("edit/a", "edit/b"))
        self.assertFalse(diff.is_empty)

    def test_empty_against_populated(self) -> None:
        empty = manifest_from_records([])
        self.write("x", b"1")
        full = build_manifest(self.root)
        self.assertEqual(diff_manifests(empty, full), ManifestDiff(("x",), (), ()))
        self.assertEqual(diff_manifests(full, empty), ManifestDiff((), ("x",), ()))

    def test_rejects_non_manifests(self) -> None:
        empty = manifest_from_records([])
        with self.assertRaises(TreeDigestError):
            diff_manifests(empty, [])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            diff_manifests(None, empty)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
