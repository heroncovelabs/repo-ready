import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_146 import (
    FileEntry,
    Manifest,
    ManifestDiff,
    TreeDigestError,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel_path: str, data: bytes = b"") -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class BuildManifestTests(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_records_sorted_entries_with_size_and_hash(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"")
        self.write("a/b/c.bin", b"\x00\x01")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a/b/c.bin", 2, sha(b"\x00\x01")),
                FileEntry("a/z.txt", 0, EMPTY_SHA),
                FileEntry("b.txt", 3, sha(b"bee")),
            ),
        )

    def test_canonical_text_and_digest(self) -> None:
        self.write("x", b"hello")
        manifest = build_manifest(self.root)
        expected = f"{sha(b'hello')}  5  x\n"
        self.assertEqual(manifest.to_text(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode()))

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 512 + b"tail"
        self.write("big", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_deterministic_across_creation_order(self) -> None:
        self.write("one/a", b"1")
        self.write("two/b", b"2")
        first = build_manifest(self.root)
        with tempfile.TemporaryDirectory() as other:
            for rel_path, data in (("two/b", b"2"), ("one/a", b"1")):
                path = Path(other, rel_path)
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
            second = build_manifest(other)
        self.assertEqual(first, second)
        self.assertEqual(first.digest, second.digest)

    def test_empty_subdirectories_are_ignored(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_exclude_basename_pattern(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/also.pyc", b"d")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([entry.path for entry in manifest.entries], ["keep.py"])

    def test_exclude_path_pattern(self) -> None:
        self.write("build/out.txt", b"o")
        self.write("src/build/kept.txt", b"k")
        manifest = build_manifest(self.root, exclude=("build/*",))
        self.assertEqual([entry.path for entry in manifest.entries], ["src/build/kept.txt"])

    def test_excluded_directory_is_pruned(self) -> None:
        self.write(".git/HEAD", b"ref")
        self.write("file", b"f")
        os.symlink("HEAD", self.root / ".git" / "link")
        manifest = build_manifest(self.root, exclude=[".git"])
        self.assertEqual([entry.path for entry in manifest.entries], ["file"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        manifest = build_manifest(self.root, exclude=["*.md"])
        self.assertEqual([entry.path for entry in manifest.entries], ["README.MD"])

    def test_excluded_symlink_is_skipped(self) -> None:
        self.write("target", b"t")
        os.symlink("target", self.root / "link")
        manifest = build_manifest(self.root, exclude=["link"])
        self.assertEqual([entry.path for entry in manifest.entries], ["target"])

    def test_rejects_file_symlink(self) -> None:
        self.write("target", b"t")
        os.symlink("target", self.root / "link")
        with self.assertRaisesRegex(TreeDigestError, "symlinks are not supported: link"):
            build_manifest(self.root)

    def test_rejects_directory_symlink(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "sub", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlinks"):
            build_manifest(self.root)

    def test_rejects_dangling_symlink(self) -> None:
        os.symlink("missing", self.root / "dangling")
        with self.assertRaisesRegex(TreeDigestError, "symlinks"):
            build_manifest(self.root)

    def test_rejects_symlink_root(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "root must not be a symlink"):
            build_manifest(self.root / "alias")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_file(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type: pipe"):
            build_manifest(self.root)

    def test_rejects_missing_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")

    def test_rejects_file_root(self) -> None:
        path = self.write("file", b"f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(path)

    def test_rejects_string_exclude(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a string"):
            build_manifest(self.root, exclude="*.pyc")

    def test_rejects_invalid_patterns(self) -> None:
        for pattern in ("", None, 3):
            with self.subTest(pattern=pattern), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=[pattern])

    def test_rejects_unrepresentable_file_name(self) -> None:
        self.write("bad\nname", b"x")
        with self.assertRaisesRegex(TreeDigestError, "forbidden character"):
            build_manifest(self.root)


class FileEntryTests(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", 0, EMPTY_SHA).size, 0)
        self.assertEqual(FileEntry("a/b c", 2**63, "f" * 64).path, "a/b c")

    def test_rejects_invalid_paths(self) -> None:
        for path in ("", "/abs", "a/", "a//b", "./a", "a/../b", "..", "a\\b", "a\rb", None):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                FileEntry(path, 0, EMPTY_SHA)

    def test_rejects_invalid_sizes(self) -> None:
        for size in (-1, True, 1.0, "1", None):
            with self.subTest(size=size), self.assertRaises(TreeDigestError):
                FileEntry("a", size, EMPTY_SHA)

    def test_rejects_invalid_digests(self) -> None:
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                FileEntry("a", 0, digest)


class ManifestTests(unittest.TestCase):
    def test_from_entries_sorts(self) -> None:
        b = FileEntry("b", 0, EMPTY_SHA)
        a = FileEntry("a", 0, EMPTY_SHA)
        self.assertEqual(Manifest.from_entries([b, a]).entries, (a, b))

    def test_rejects_unsorted_entries(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "sorted"):
            Manifest((FileEntry("b", 0, EMPTY_SHA), FileEntry("a", 0, EMPTY_SHA)))

    def test_rejects_duplicate_paths(self) -> None:
        entry = FileEntry("a", 0, EMPTY_SHA)
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            Manifest.from_entries([entry, FileEntry("a", 1, "0" * 64)])
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            Manifest((entry, entry))

    def test_rejects_non_tuple_or_foreign_entries(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest([FileEntry("a", 0, EMPTY_SHA)])
        with self.assertRaises(TreeDigestError):
            Manifest(("a",))


class ParseManifestTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        manifest = Manifest.from_entries(
            [FileEntry("dir/b", 10, "1" * 64), FileEntry("a b", 0, EMPTY_SHA)]
        )
        parsed = parse_manifest(manifest.to_text())
        self.assertEqual(parsed, manifest)
        self.assertEqual(parsed.digest, manifest.digest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest(()))

    def test_path_may_contain_separator(self) -> None:
        manifest = parse_manifest(f"{EMPTY_SHA}  0  a  b\n")
        self.assertEqual(manifest.entries[0].path, "a  b")

    def test_rejects_malformed_records(self) -> None:
        cases = {
            "missing newline": f"{EMPTY_SHA}  0  a",
            "blank line": "\n",
            "too few fields": f"{EMPTY_SHA}  0\n",
            "single space": f"{EMPTY_SHA} 0 a\n",
            "negative size": f"{EMPTY_SHA}  -1  a\n",
            "leading zero": f"{EMPTY_SHA}  01  a\n",
            "non-numeric size": f"{EMPTY_SHA}  x  a\n",
            "bad digest": f"{'z' * 64}  0  a\n",
            "absolute path": f"{EMPTY_SHA}  0  /a\n",
            "empty path": f"{EMPTY_SHA}  0  \n",
            "unsorted": f"{EMPTY_SHA}  0  b\n{EMPTY_SHA}  0  a\n",
            "duplicate": f"{EMPTY_SHA}  0  a\n{EMPTY_SHA}  0  a\n",
            "crlf": f"{EMPTY_SHA}  0  a\r\n",
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA}  0  a\nbroken\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")


class DiffManifestsTests(unittest.TestCase):
    def test_identical_manifests(self) -> None:
        manifest = Manifest.from_entries([FileEntry("a", 0, EMPTY_SHA)])
        diff = diff_manifests(manifest, manifest)
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.is_empty)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).is_empty)

    def test_added_removed_changed_sorted(self) -> None:
        old = Manifest.from_entries(
            [
                FileEntry("same", 1, "1" * 64),
                FileEntry("z-gone", 1, "1" * 64),
                FileEntry("a-gone", 1, "1" * 64),
                FileEntry("hash", 1, "1" * 64),
                FileEntry("size", 1, "1" * 64),
            ]
        )
        new = Manifest.from_entries(
            [
                FileEntry("same", 1, "1" * 64),
                FileEntry("y-new", 1, "1" * 64),
                FileEntry("b-new", 1, "1" * 64),
                FileEntry("hash", 1, "2" * 64),
                FileEntry("size", 2, "1" * 64),
            ]
        )
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("b-new", "y-new"))
        self.assertEqual(diff.removed, ("a-gone", "z-gone"))
        self.assertEqual(diff.changed, ("hash", "size"))
        self.assertFalse(diff.is_empty)

    def test_diff_of_built_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").write_bytes(b"1")
            (root / "b").write_bytes(b"2")
            before = build_manifest(root)
            (root / "a").write_bytes(b"changed")
            (root / "b").unlink()
            (root / "c").write_bytes(b"3")
            after = build_manifest(root)
        self.assertEqual(diff_manifests(before, after), ManifestDiff(("c",), ("b",), ("a",)))

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(Manifest(()), "not a manifest")


if __name__ == "__main__":
    unittest.main()
