import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_236 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
    render_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


class BuildManifestTest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_records_sorted_entries_with_size_and_digest(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"")
        self.write("a/c.txt", b"sea")
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a/c.txt", 3, sha(b"sea")),
                FileEntry("a/z.txt", 0, EMPTY_SHA),
                FileEntry("b.txt", 3, sha(b"bee")),
            ),
        )

    def test_empty_subdirectories_are_ignored(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_digest_is_deterministic_and_content_sensitive(self) -> None:
        self.write("x", b"one")
        first = build_manifest(self.root)
        self.assertEqual(first.digest, build_manifest(self.root).digest)
        self.assertEqual(first.digest, sha(render_manifest(first).encode("utf-8")))
        self.write("x", b"two")
        self.assertNotEqual(first.digest, build_manifest(self.root).digest)

    def test_large_file_spanning_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry, FileEntry("big.bin", len(data), sha(data)))

    def test_exclude_by_basename_and_path(self) -> None:
        self.write("keep.py", b"k")
        self.write("skip.pyc", b"s")
        self.write("pkg/mod.pyc", b"s")
        self.write("pkg/mod.py", b"m")
        self.write("docs/readme.md", b"r")
        manifest = build_manifest(self.root, exclude=["*.pyc", "docs/*"])
        self.assertEqual([entry.path for entry in manifest.entries], ["keep.py", "pkg/mod.py"])

    def test_excluded_directory_is_pruned(self) -> None:
        self.write(".git/HEAD", b"ref")
        self.write("src/main.py", b"m")
        manifest = build_manifest(self.root, exclude=(".git",))
        self.assertEqual([entry.path for entry in manifest.entries], ["src/main.py"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("A.TXT", b"a")
        manifest = build_manifest(self.root, exclude=["*.txt"])
        self.assertEqual([entry.path for entry in manifest.entries], ["A.TXT"])

    def test_file_symlink_is_rejected(self) -> None:
        target = self.write("real.txt", b"r")
        (self.root / "link.txt").symlink_to(target)
        with self.assertRaisesRegex(TreeDigestError, "symlink.*link.txt"):
            build_manifest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        self.write("real/f", b"r")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "loop").symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "sub/loop"):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        (self.root / "dangling").symlink_to(self.root / "missing")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_excluded_symlink_is_skipped(self) -> None:
        self.write("real.txt", b"r")
        (self.root / "link.txt").symlink_to(self.root / "real.txt")
        manifest = build_manifest(self.root, exclude=["link.txt"])
        self.assertEqual([entry.path for entry in manifest.entries], ["real.txt"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires os.mkfifo")
    def test_special_file_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_symlinked_root_is_rejected(self) -> None:
        (self.root / "real").mkdir()
        (self.root / "alias").symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root / "alias")

    def test_missing_root_and_file_root_are_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.root / "missing")
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.write("file", b""))

    def test_invalid_root_type(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(123)  # type: ignore[arg-type]

    def test_invalid_exclude_patterns(self) -> None:
        for exclude in ("*.pyc", b"*.pyc", [""], [None], ["ok", 3]):
            with self.subTest(exclude=exclude), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=exclude)  # type: ignore[arg-type]


class FileEntryTest(unittest.TestCase):
    def test_valid_boundary_values(self) -> None:
        entry = FileEntry("a b/c d.txt", 0, "0" * 64)
        self.assertEqual(entry.size, 0)

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\rb", "a\x00b", 5):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                FileEntry(path, 1, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_sizes(self) -> None:
        for size in (-1, True, 1.0, "1", None):
            with self.subTest(size=size), self.assertRaises(TreeDigestError):
                FileEntry("a", size, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for digest in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                FileEntry("a", 1, digest)  # type: ignore[arg-type]


class TreeManifestTest(unittest.TestCase):
    def test_entries_are_sorted(self) -> None:
        b = FileEntry("b", 1, EMPTY_SHA)
        a = FileEntry("a", 1, EMPTY_SHA)
        self.assertEqual(TreeManifest((b, a)).entries, (a, b))

    def test_equal_regardless_of_input_order(self) -> None:
        a = FileEntry("a", 1, EMPTY_SHA)
        b = FileEntry("b", 2, EMPTY_SHA)
        self.assertEqual(TreeManifest((a, b)), TreeManifest((b, a)))
        self.assertEqual(TreeManifest((a, b)).digest, TreeManifest((b, a)).digest)

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            TreeManifest((FileEntry("a", 1, EMPTY_SHA), FileEntry("a", 2, EMPTY_SHA)))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            TreeManifest(("a",))  # type: ignore[arg-type]


class RenderParseTest(unittest.TestCase):
    def test_empty_round_trip(self) -> None:
        self.assertEqual(render_manifest(TreeManifest()), "")
        self.assertEqual(parse_manifest(""), TreeManifest())

    def test_render_format(self) -> None:
        manifest = TreeManifest((FileEntry("z", 3, "f" * 64), FileEntry("dir/a b", 0, EMPTY_SHA)))
        self.assertEqual(
            render_manifest(manifest),
            f"{EMPTY_SHA} 0 dir/a b\n{'f' * 64} 3 z\n",
        )

    def test_round_trip(self) -> None:
        manifest = TreeManifest(
            (FileEntry("a", 10, "a" * 64), FileEntry("b/c d", 0, EMPTY_SHA), FileEntry("é x", 1, "1" * 64))
        )
        self.assertEqual(parse_manifest(render_manifest(manifest)), manifest)

    def test_parse_accepts_unsorted_records(self) -> None:
        text = f"{'b' * 64} 2 b\n{'a' * 64} 1 a\n"
        self.assertEqual([entry.path for entry in parse_manifest(text).entries], ["a", "b"])

    def test_malformed_records(self) -> None:
        cases = {
            "missing newline": f"{EMPTY_SHA} 0 a",
            "blank line": f"{EMPTY_SHA} 0 a\n\n",
            "too few fields": f"{EMPTY_SHA} 0\n",
            "bad digest": f"{'x' * 64} 0 a\n",
            "negative size": f"{EMPTY_SHA} -1 a\n",
            "leading zero size": f"{EMPTY_SHA} 01 a\n",
            "non-numeric size": f"{EMPTY_SHA} one a\n",
            "absolute path": f"{EMPTY_SHA} 0 /a\n",
            "carriage return": f"{EMPTY_SHA} 0 a\r\n",
            "duplicate": f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} 1 a\n",
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} x b\n")

    def test_invalid_argument_types(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            render_manifest([])  # type: ignore[arg-type]


class DiffManifestsTest(TreeTestCase):
    def test_identical_manifests(self) -> None:
        manifest = TreeManifest((FileEntry("a", 1, EMPTY_SHA),))
        diff = diff_manifests(manifest, manifest)
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, ManifestDiff((), (), ()))

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(TreeManifest(), TreeManifest()).is_empty)

    def test_added_removed_changed_sorted(self) -> None:
        self.write("same", b"s")
        self.write("gone2", b"g")
        self.write("gone1", b"g")
        self.write("edit", b"old")
        old = build_manifest(self.root)
        (self.root / "gone1").unlink()
        (self.root / "gone2").unlink()
        self.write("edit", b"new")
        self.write("new/b", b"b")
        self.write("new/a", b"a")
        diff = diff_manifests(old, build_manifest(self.root))
        self.assertFalse(diff.is_empty)
        self.assertEqual(diff, ManifestDiff(("new/a", "new/b"), ("gone1", "gone2"), ("edit",)))

    def test_size_only_change_counts(self) -> None:
        old = TreeManifest((FileEntry("a", 1, EMPTY_SHA),))
        new = TreeManifest((FileEntry("a", 2, EMPTY_SHA),))
        self.assertEqual(diff_manifests(old, new).changed, ("a",))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(TreeManifest(), {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
