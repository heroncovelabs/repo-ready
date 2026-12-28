import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_216 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"") -> FileEntry:
    return FileEntry(path, len(data), sha(data))


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel_path: str, data: bytes) -> None:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TestFileEntry(unittest.TestCase):
    def test_canonical_line(self) -> None:
        self.assertEqual(entry("a/b.txt", b"hi").canonical_line(), f"{sha(b'hi')} 2 a/b.txt")

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").size = 3  # type: ignore[misc]

    def test_accepts_zero_size_and_spaces_in_path(self) -> None:
        self.assertEqual(FileEntry("dir name/a b", 0, EMPTY_SHA).path, "dir name/a b")

    def test_rejects_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\nb", "a\rb", None, 3):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                FileEntry(path, 0, EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_invalid_sizes(self) -> None:
        for size in (-1, True, 1.0, "1", None):
            with self.subTest(size=size), self.assertRaises(TreeDigestError):
                FileEntry("a", size, EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_invalid_hashes(self) -> None:
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                FileEntry("a", 0, digest)  # type: ignore[arg-type]


class TestTreeManifest(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = TreeManifest()
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.canonical_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_sorts_entries_by_path(self) -> None:
        manifest = TreeManifest((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual([e.path for e in manifest.entries], ["a", "a/z", "b"])
        self.assertEqual(manifest, TreeManifest((entry("a"), entry("b"), entry("a/z"))))

    def test_digest_hashes_canonical_text(self) -> None:
        manifest = TreeManifest((entry("x", b"1"), entry("y", b"22")))
        expected = f"{sha(b'1')} 1 x\n{sha(b'22')} 2 y\n"
        self.assertEqual(manifest.canonical_text(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode()))

    def test_rejects_duplicates(self) -> None:
        with self.assertRaises(TreeDigestError):
            TreeManifest((entry("a", b"1"), entry("a", b"2")))

    def test_rejects_non_tuple_and_foreign_entries(self) -> None:
        with self.assertRaises(TreeDigestError):
            TreeManifest([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            TreeManifest(("a",))  # type: ignore[arg-type]


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_manifest(self.root), TreeManifest())

    def test_records_nested_files_in_sorted_order(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/c.txt", b"")
        self.write("a/b/d.bin", bytes(range(256)) * 300)
        (self.root / "empty_dir").mkdir()
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                entry("a/b/d.bin", bytes(range(256)) * 300),
                entry("a/c.txt", b""),
                entry("b.txt", b"bee"),
            ),
        )

    def test_digest_is_independent_of_root_location(self) -> None:
        self.write("x/y", b"data")
        with tempfile.TemporaryDirectory() as other:
            Path(other, "x").mkdir()
            Path(other, "x", "y").write_bytes(b"data")
            self.assertEqual(build_manifest(self.root).digest, build_manifest(other).digest)

    def test_name_patterns_exclude_files_and_prune_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/mod.pyc", b"c")
        self.write("pkg/mod.py", b"m")
        manifest = build_manifest(self.root, exclude=["*.pyc", "__pycache__"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py", "pkg/mod.py"])

    def test_path_patterns_match_relative_path(self) -> None:
        self.write("build/out.txt", b"o")
        self.write("src/build/keep.txt", b"k")
        manifest = build_manifest(self.root, exclude=("build/*",))
        self.assertEqual([e.path for e in manifest.entries], ["src/build/keep.txt"])

    def test_matching_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        manifest = build_manifest(self.root, exclude=["*.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.MD"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_rejects_symlinks(self) -> None:
        self.write("target.txt", b"t")
        os.symlink(self.root / "target.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_rejects_directory_symlinks(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_excluded_symlinks_are_ignored(self) -> None:
        self.write("target.txt", b"t")
        os.symlink(self.root / "target.txt", self.root / "link.lnk")
        manifest = build_manifest(self.root, exclude=["*.lnk"])
        self.assertEqual([e.path for e in manifest.entries], ["target.txt"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_rejects_symlinked_root(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root / "alias")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unavailable")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported"):
            build_manifest(self.root)

    def test_rejects_missing_or_file_root(self) -> None:
        self.write("file.txt", b"f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "file.txt")

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(None)  # type: ignore[arg-type]
        for exclude in ("*.pyc", b"*.pyc", 5, [""], [None]):
            with self.subTest(exclude=exclude), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=exclude)  # type: ignore[arg-type]


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("a b/c", b"spaces")
        self.write("z", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.canonical_text()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest())

    def test_sorts_unordered_records(self) -> None:
        text = f"{EMPTY_SHA} 0 b\n{EMPTY_SHA} 0 a\n"
        self.assertEqual([e.path for e in parse_manifest(text).entries], ["a", "b"])

    def test_rejects_malformed_records(self) -> None:
        bad_lines = (
            "",
            "garbage",
            f"{EMPTY_SHA} 0",
            f"{EMPTY_SHA} 0 ",
            f"{EMPTY_SHA}  0 a",
            f"{EMPTY_SHA} -1 a",
            f"{EMPTY_SHA} 01 a",
            f"{EMPTY_SHA.upper()} 0 a",
            f"{EMPTY_SHA[:-1]} 0 a",
        )
        for line in bad_lines:
            with self.subTest(line=line), self.assertRaisesRegex(TreeDigestError, "line 1"):
                parse_manifest(line + "\n")

    def test_rejects_invalid_paths_with_line_number(self) -> None:
        text = f"{EMPTY_SHA} 0 ok\n{EMPTY_SHA} 0 ../escape\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_rejects_duplicates_and_missing_newline(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            parse_manifest(f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} 0 a\n")
        with self.assertRaisesRegex(TreeDigestError, "newline"):
            parse_manifest(f"{EMPTY_SHA} 0 a")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]


class TestDiffManifests(unittest.TestCase):
    def test_identical_manifests(self) -> None:
        manifest = TreeManifest((entry("a", b"1"),))
        diff = diff_manifests(manifest, manifest)
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.is_empty)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(TreeManifest(), TreeManifest()).is_empty)

    def test_reports_sorted_changes(self) -> None:
        before = TreeManifest(
            (entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"1"), entry("old", b"o"))
        )
        after = TreeManifest(
            (entry("keep", b"k"), entry("new", b"n"), entry("edit", b"2"), entry("added", b"a"))
        )
        diff = diff_manifests(before, after)
        self.assertEqual(diff.added, ("added", "new"))
        self.assertEqual(diff.removed, ("gone", "old"))
        self.assertEqual(diff.changed, ("edit",))
        self.assertFalse(diff.is_empty)

    def test_detects_size_only_difference(self) -> None:
        before = TreeManifest((FileEntry("a", 1, EMPTY_SHA),))
        after = TreeManifest((FileEntry("a", 2, EMPTY_SHA),))
        self.assertEqual(diff_manifests(before, after).changed, ("a",))

    def test_rejects_non_manifests(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(TreeManifest(), ())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
