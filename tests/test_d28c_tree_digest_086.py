import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_086 import (
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"") -> ManifestEntry:
    return ManifestEntry(path=path, size=len(data), sha256=sha(data))


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class BuildManifestTests(TreeTestCase):
    def test_empty_directory_has_no_entries(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_records_nested_files_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/c/d.txt", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (entry("a/c/d.txt"), entry("a/z.txt", b"zed"), entry("b.txt", b"bee")),
        )

    def test_canonical_text_and_digest(self) -> None:
        self.write("x", b"hello")
        manifest = build_manifest(self.root)
        expected = f"{sha(b'hello')}  5  x\n"
        self.assertEqual(manifest.to_text(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode("utf-8")))

    def test_digest_ignores_mtime_and_depends_on_content(self) -> None:
        path = self.write("f", b"one")
        first = build_manifest(self.root).digest
        os.utime(path, (1, 1))
        self.assertEqual(build_manifest(self.root).digest, first)
        path.write_bytes(b"two")
        self.assertNotEqual(build_manifest(self.root).digest, first)

    def test_empty_subdirectories_are_not_recorded(self) -> None:
        (self.root / "empty").mkdir()
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (200_000 + 7)
        self.write("big.bin", data)
        self.assertEqual(build_manifest(self.root).entries, (entry("big.bin", data),))

    def test_accepts_str_root(self) -> None:
        self.write("a", b"1")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_exclude_basename_pattern_matches_at_any_depth(self) -> None:
        self.write("keep.py", b"")
        self.write("drop.pyc", b"")
        self.write("pkg/__pycache__/mod.pyc", b"")
        self.write("pkg/mod.py", b"")
        manifest = build_manifest(self.root, exclude=["*.pyc", "__pycache__"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py", "pkg/mod.py"])

    def test_exclude_path_pattern_matches_relative_path(self) -> None:
        self.write("build/out.txt", b"")
        self.write("src/build/keep.txt", b"")
        manifest = build_manifest(self.root, exclude=("build/*",))
        self.assertEqual([e.path for e in manifest.entries], ["src/build/keep.txt"])
        manifest = build_manifest(self.root, exclude=("src/*",))
        self.assertEqual([e.path for e in manifest.entries], ["build/out.txt"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("README.MD", b"")
        manifest = build_manifest(self.root, exclude=["*.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.MD"])

    def test_excluded_directory_is_not_descended(self) -> None:
        self.write("ok.txt", b"")
        (self.root / "vendor").mkdir()
        os.symlink(self.root / "ok.txt", self.root / "vendor" / "link")
        manifest = build_manifest(self.root, exclude=["vendor"])
        self.assertEqual([e.path for e in manifest.entries], ["ok.txt"])

    def test_rejects_file_symlink(self) -> None:
        self.write("target", b"data")
        os.symlink(self.root / "target", self.root / "link")
        with self.assertRaisesRegex(TreeDigestError, "symlink.*link"):
            build_manifest(self.root)

    def test_rejects_directory_symlink(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    def test_excluded_symlink_is_ignored(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        self.assertEqual(build_manifest(self.root, exclude=["dangling"]).entries, ())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type: pipe"):
            build_manifest(self.root)

    def test_rejects_symlink_root(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "root must not be a symlink"):
            build_manifest(self.root / "alias")

    def test_rejects_missing_or_file_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")
        path = self.write("file", b"")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(path)

    def test_rejects_non_path_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "root must be a path"):
            build_manifest(42)  # type: ignore[arg-type]

    def test_rejects_invalid_patterns(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a single str"):
            build_manifest(self.root, exclude="*.pyc")
        for bad in ([""], [None], [b"*.pyc"]):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=bad)  # type: ignore[arg-type]


class ManifestEntryTests(unittest.TestCase):
    def test_valid_entry_line(self) -> None:
        item = ManifestEntry(path="dir/file name.txt", size=0, sha256=EMPTY_SHA)
        self.assertEqual(item.to_line(), f"{EMPTY_SHA}  0  dir/file name.txt")

    def test_rejects_bad_paths(self) -> None:
        for bad in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\0b", 3):
            with self.subTest(path=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path=bad, size=0, sha256=EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_bad_sizes(self) -> None:
        for bad in (-1, True, 1.0, "1"):
            with self.subTest(size=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path="a", size=bad, sha256=EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for bad in ("", EMPTY_SHA.upper(), EMPTY_SHA[:-1], EMPTY_SHA + "0", "g" * 64, None):
            with self.subTest(sha256=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path="a", size=0, sha256=bad)  # type: ignore[arg-type]


class TreeManifestTests(unittest.TestCase):
    def test_entries_are_sorted_regardless_of_input_order(self) -> None:
        a, b = entry("a"), entry("b")
        self.assertEqual(TreeManifest((b, a)), TreeManifest((a, b)))
        self.assertEqual(TreeManifest((b, a)).entries, (a, b))

    def test_sort_is_by_code_point(self) -> None:
        manifest = TreeManifest((entry("a"), entry("B"), entry("a/b"), entry("a.b")))
        self.assertEqual([e.path for e in manifest.entries], ["B", "a", "a.b", "a/b"])

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "duplicate manifest path: 'a'"):
            TreeManifest((entry("a", b"1"), entry("a", b"2")))

    def test_rejects_non_entries(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "ManifestEntry"):
            TreeManifest(("a",))  # type: ignore[arg-type]


class ParseManifestTests(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("a b/c  d.txt", b"spaces")
        self.write("z", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest(()))

    def test_non_newline_line_breaks_in_paths_round_trip(self) -> None:
        manifest = TreeManifest((entry("a b"), entry("c\x0bd")))
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_rejects_malformed_records(self) -> None:
        cases = {
            "missing newline": f"{EMPTY_SHA}  0  a",
            "blank line": "\n",
            "single space": f"{EMPTY_SHA} 0 a\n",
            "missing path": f"{EMPTY_SHA}  0\n",
            "negative size": f"{EMPTY_SHA}  -1  a\n",
            "padded size": f"{EMPTY_SHA}  01  a\n",
            "unicode digit": f"{EMPTY_SHA}  ١  a\n",
            "bad digest": f"{'X' * 64}  0  a\n",
            "bad path": f"{EMPTY_SHA}  0  /a\n",
            "duplicate": f"{EMPTY_SHA}  0  a\n{EMPTY_SHA}  0  a\n",
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA}  0  a\nnonsense\n"
        with self.assertRaisesRegex(TreeDigestError, "^line 2:"):
            parse_manifest(text)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]


class DiffManifestsTests(unittest.TestCase):
    def test_identical_manifests(self) -> None:
        manifest = TreeManifest((entry("a", b"1"),))
        result = diff_manifests(manifest, manifest)
        self.assertEqual(result, ManifestDiff(added=(), removed=(), changed=()))
        self.assertTrue(result.is_empty)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(TreeManifest(()), TreeManifest(())).is_empty)

    def test_added_removed_and_changed_are_sorted(self) -> None:
        before = TreeManifest((entry("keep", b"k"), entry("old2"), entry("old1"), entry("mod", b"1")))
        after = TreeManifest((entry("new2"), entry("keep", b"k"), entry("new1"), entry("mod", b"22")))
        result = diff_manifests(before, after)
        self.assertEqual(result.added, (entry("new1"), entry("new2")))
        self.assertEqual(result.removed, (entry("old1"), entry("old2")))
        self.assertEqual(result.changed, ((entry("mod", b"1"), entry("mod", b"22")),))
        self.assertFalse(result.is_empty)

    def test_same_size_different_content_is_changed(self) -> None:
        result = diff_manifests(TreeManifest((entry("f", b"a"),)), TreeManifest((entry("f", b"b"),)))
        self.assertEqual(len(result.changed), 1)

    def test_rejects_non_manifests(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "before must be a TreeManifest"):
            diff_manifests([], TreeManifest(()))  # type: ignore[arg-type]
        with self.assertRaisesRegex(TreeDigestError, "after must be a TreeManifest"):
            diff_manifests(TreeManifest(()), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
