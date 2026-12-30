import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_120 import (
    MODE_EXECUTABLE,
    MODE_FILE,
    MODE_SYMLINK,
    DigestIndex,
    DigestIndexError,
    EntryChange,
    FileEntry,
    IndexDiff,
    Rename,
    build_index,
    diff_indexes,
    filter_index,
    parse_index,
    validate_ignore_patterns,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


A, B, C = sha(b"a"), sha(b"b"), sha(b"c")


def index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(entries)


class TestFileEntry(unittest.TestCase):
    def test_defaults_and_line(self) -> None:
        entry = FileEntry("src/a.py", A)
        self.assertEqual(entry.mode, MODE_FILE)
        self.assertEqual(entry.to_line(), f"100644 {A}  src/a.py")
        self.assertEqual(FileEntry("l", B, MODE_SYMLINK).to_line(), f"120000 {B}  l")

    def test_is_frozen(self) -> None:
        entry = FileEntry("a", A)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.path = "b"  # type: ignore[misc]

    def test_rejects_bad_paths(self) -> None:
        bad_paths = (
            "", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\nb", "a\x00", "tab\there",
            "a\x85", "a\N{LINE SEPARATOR}b", 3, None,
        )
        for path in bad_paths:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                FileEntry(path, A)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ("", A[:-1], A + "0", A.upper(), "g" * 64, A + "\n", b"a" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                FileEntry("a", digest)  # type: ignore[arg-type]

    def test_rejects_bad_modes(self) -> None:
        for mode in (0o644, 0o755, 0o100600, 0o040000, 0, -1, True, "100644", 33188.0, None):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                FileEntry("a", A, mode)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(DigestIndex().entries, ())
        self.assertEqual(DigestIndex().to_text(), "")
        self.assertEqual(DigestIndex().paths(), ())

    def test_sorts_entries(self) -> None:
        idx = index(FileEntry("b", B), FileEntry("a/z", A), FileEntry("a", C))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))
        self.assertEqual(idx, index(FileEntry("a", C), FileEntry("b", B), FileEntry("a/z", A)))

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(FileEntry("a", A), FileEntry("a", B))
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        for entries in (None, "a", FileEntry("a", A)):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)  # type: ignore[arg-type]

    def test_text_round_trip(self) -> None:
        idx = index(FileEntry("run.sh", B, MODE_EXECUTABLE), FileEntry("a b.txt", A), FileEntry("link", C, MODE_SYMLINK))
        text = idx.to_text()
        self.assertEqual(
            text,
            f"100644 {A}  a b.txt\n120000 {C}  link\n100755 {B}  run.sh\n",
        )
        self.assertEqual(parse_index(text), idx)


class TestParseIndex(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_text(self) -> None:
        good = f"100644 {A}  a"
        cases = [
            good,  # missing final newline
            "\n",
            good + "\n\n",
            good + "\r\n",
            f"100644 {A} a\n",
            f"100644  {A}  a\n",
            f"100644 {A}  \n",
            f"100600 {A}  a\n",
            f"040000 {A}  a\n",
            f"0100644 {A}  a\n",
            f"100644 {A.upper()}  a\n",
            f"100644 {A[:-1]}  a\n",
            f" 100644 {A}  a\n",
            f"100644 {A}  /a\n",
            f"100644 {A}  a/../b\n",
            f"100644 {A}  a\x00\n",
            f"100644 {A}  b\n100644 {B}  a\n",
            f"100644 {A}  a\n100644 {B}  a\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"", ["x"]):
            with self.subTest(value=value), self.assertRaises(DigestIndexError):
                parse_index(value)  # type: ignore[arg-type]


class TestIgnorePatterns(unittest.TestCase):
    def test_accepts_sequences(self) -> None:
        self.assertEqual(validate_ignore_patterns([]), ())
        self.assertEqual(validate_ignore_patterns(["*.pyc", "build"]), ("*.pyc", "build"))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", b"x", None, {"*.pyc"}, [""], ["/abs"], ["a\n"], ["ok", 1]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_patterns(patterns)  # type: ignore[arg-type]

    def test_filter_index_matches_parents(self) -> None:
        idx = index(
            FileEntry("build/out/x.bin", A),
            FileEntry("src/build/keep.py", A),
            FileEntry("src/m.pyc", B),
            FileEntry("src/m.py", C),
        )
        self.assertEqual(filter_index(idx, ["build", "*.pyc"]).paths(), ("src/build/keep.py", "src/m.py"))
        self.assertEqual(filter_index(idx, []), idx)
        self.assertEqual(filter_index(DigestIndex(), ["*"]), DigestIndex())

    def test_filter_index_is_case_sensitive_and_validates(self) -> None:
        idx = index(FileEntry("README.MD", A))
        self.assertEqual(filter_index(idx, ["*.md"]), idx)
        with self.assertRaises(DigestIndexError):
            filter_index(idx, [""])
        with self.assertRaises(DigestIndexError):
            filter_index("not an index", [])  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_modes_and_symlinks(self) -> None:
        self.write("a.txt", b"a")
        self.write("bin/run", b"b", 0o755)
        self.write("deep/er/empty", b"")
        (self.root / "deep" / "nothing").mkdir()
        os.symlink("a.txt", self.root / "link")
        os.symlink("deep", self.root / "dirlink")

        self.assertEqual(
            build_index(str(self.root)),
            index(
                FileEntry("a.txt", A),
                FileEntry("bin/run", B, MODE_EXECUTABLE),
                FileEntry("deep/er/empty", sha(b"")),
                FileEntry("dirlink", sha(b"deep"), MODE_SYMLINK),
                FileEntry("link", sha(b"a.txt"), MODE_SYMLINK),
            ),
        )

    def test_large_file_digest(self) -> None:
        data = bytes(range(256)) * 1000
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).entries, (FileEntry("big.bin", sha(data)),))

    def test_ignore_globs_prune_directories(self) -> None:
        self.write("keep.py", b"a")
        self.write("drop.pyc", b"b")
        self.write("pkg/drop.pyc", b"b")
        self.write("node_modules/x/y.js", b"c")
        self.write("pkg/node_modules/z.js", b"c")
        idx = build_index(self.root, ignore=["*.pyc", "node_modules"])
        self.assertEqual(idx.paths(), ("keep.py", "pkg/node_modules/z.js"))
        self.assertEqual(idx, filter_index(build_index(self.root), ["*.pyc", "node_modules"]))

    def test_is_deterministic(self) -> None:
        for name in ("c", "a", "b/x", "b/y"):
            self.write(name, name.encode())
        first = build_index(self.root)
        self.assertEqual(first.to_text(), build_index(self.root).to_text())
        self.assertEqual(parse_index(first.to_text()), first)

    def test_rejects_bad_roots_and_names(self) -> None:
        self.write("file", b"a")
        for root in (self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]
        self.write("bad\nname", b"a")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual(build_index(self.root, ignore=["pipe"]), DigestIndex())


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        idx = index(FileEntry("a", A))
        self.assertTrue(diff_indexes(idx, idx).is_empty)
        self.assertEqual(diff_indexes(DigestIndex(), DigestIndex()), IndexDiff())

    def test_added_removed_changed(self) -> None:
        old = index(FileEntry("keep", A), FileEntry("edit", A), FileEntry("chmod", B), FileEntry("gone", B))
        new = index(
            FileEntry("keep", A),
            FileEntry("edit", C),
            FileEntry("chmod", B, MODE_EXECUTABLE),
            FileEntry("new", C),
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (FileEntry("new", C),))
        self.assertEqual(diff.removed, (FileEntry("gone", B),))
        self.assertEqual([change.path for change in diff.changed], ["chmod", "edit"])
        chmod, edit = diff.changed
        self.assertEqual((chmod.content_changed, chmod.mode_changed), (False, True))
        self.assertEqual((edit.content_changed, edit.mode_changed), (True, False))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_from_and_to_empty(self) -> None:
        idx = index(FileEntry("b", B), FileEntry("a", A))
        self.assertEqual(diff_indexes(DigestIndex(), idx), IndexDiff(added=idx.entries))
        self.assertEqual(diff_indexes(idx, DigestIndex()), IndexDiff(removed=idx.entries))

    def test_rename_pairing(self) -> None:
        old = index(FileEntry("old/a", A), FileEntry("x.sh", B))
        new = index(FileEntry("new/a", A), FileEntry("y.sh", B, MODE_EXECUTABLE))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                Rename(FileEntry("old/a", A), FileEntry("new/a", A)),
                Rename(FileEntry("x.sh", B), FileEntry("y.sh", B, MODE_EXECUTABLE)),
            ),
        )
        self.assertEqual([rename.mode_changed for rename in diff.renamed], [False, True])
        self.assertEqual((diff.added, diff.removed, diff.changed), ((), (), ()))

    def test_duplicate_digests_pair_in_path_order(self) -> None:
        old = index(FileEntry("r2", A), FileEntry("r1", A), FileEntry("r3", A))
        new = index(FileEntry("n2", A), FileEntry("n1", A))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(rename.old.path, rename.new.path) for rename in diff.renamed],
            [("r1", "n1"), ("r2", "n2")],
        )
        self.assertEqual(diff.removed, (FileEntry("r3", A),))
        self.assertEqual(diff.added, ())

    def test_changed_path_is_not_rename_source(self) -> None:
        old = index(FileEntry("a", A))
        new = index(FileEntry("a", B), FileEntry("copy", A))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.changed, (EntryChange(FileEntry("a", A), FileEntry("a", B)),))
        self.assertEqual(diff.added, (FileEntry("copy", A),))
        self.assertEqual(diff.renamed, ())

    def test_rejects_non_indexes(self) -> None:
        for old, new in ((None, DigestIndex()), (DigestIndex(), "a"), ([], [])):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
