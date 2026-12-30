import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_250 import (
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    format_index,
    is_ignored,
    parse_index,
    validate_ignore_patterns,
)

SHA_A = hashlib.sha256(b"alpha\n").hexdigest()
SHA_B = hashlib.sha256(b"beta\n").hexdigest()
SHA_C = hashlib.sha256(b"gamma\n").hexdigest()


def entry(path: str, sha256: str = SHA_A, mode: int = 0o644, size: int = 6) -> IndexEntry:
    return IndexEntry(path, sha256, mode, size)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex(entries)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_and_boundaries(self) -> None:
        self.assertEqual(entry("a/b.txt").path, "a/b.txt")
        self.assertEqual(entry("x", mode=0).mode, 0)
        self.assertEqual(entry("x", mode=0o7777).mode, 0o7777)
        self.assertEqual(entry("x", size=0).size, 0)
        self.assertEqual(entry("dir/with space.txt").path, "dir/with space.txt")

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("x").mode = 0o755  # type: ignore[misc]

    def test_invalid_paths(self) -> None:
        for bad in ("", "/abs", "a/", "a//b", "./a", "a/../b", "..", ".", "a\\b",
                    "a\nb", "a\tb", "a\x00b", "a\x7fb", "a\rb", "a\x85b",
                    "a\N{LINE SEPARATOR}b"):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                entry(bad)
        with self.assertRaises(TypeError):
            entry(Path("a"))  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for bad in ("", SHA_A[:-1], SHA_A + "0", SHA_A.upper(), "g" * 64, SHA_A + "\n"):
            with self.subTest(sha256=bad), self.assertRaises(DigestIndexError):
                entry("x", sha256=bad)
        with self.assertRaises(TypeError):
            entry("x", sha256=None)  # type: ignore[arg-type]

    def test_invalid_mode_and_size(self) -> None:
        for bad in (-1, 0o10000):
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                entry("x", mode=bad)
        with self.assertRaises(DigestIndexError):
            entry("x", size=-1)
        for bad in (True, 1.0, "644", None):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    entry("x", mode=bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    entry("x", size=bad)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(DigestIndex().entries, ())
        self.assertEqual(DigestIndex([]).paths(), ())

    def test_sorts_entries(self) -> None:
        idx = index(entry("b"), entry("a/z"), entry("a"))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))
        self.assertEqual(list(idx.by_path()), ["a", "a/z", "b"])
        self.assertEqual(idx, index(entry("a"), entry("b"), entry("a/z")))

    def test_rejects_duplicates_and_bad_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", sha256=SHA_B))
        with self.assertRaises(TypeError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex(None)  # type: ignore[arg-type]


class TestFormatAndParse(unittest.TestCase):
    def test_round_trip(self) -> None:
        idx = index(entry("b c.txt", SHA_B, 0o755, 5), entry("a", SHA_A, 0o4755, 0))
        text = format_index(idx)
        self.assertEqual(
            text,
            f"{SHA_A} 4755 0 a\n{SHA_B} 0755 5 b c.txt\n",
        )
        self.assertEqual(parse_index(text), idx)

    def test_empty(self) -> None:
        self.assertEqual(format_index(DigestIndex()), "")
        self.assertEqual(parse_index(""), DigestIndex())

    def test_malformed_records(self) -> None:
        good = f"{SHA_A} 0644 6 a"
        bad_texts = [
            good,  # missing trailing newline
            "\n",
            good + "\n\n",
            good + "\r\n",
            "\n" + good + "\n",
            f"{SHA_A} 644 6 a\n",
            f"{SHA_A} 00644 6 a\n",
            f"{SHA_A} 0648 6 a\n",
            f"{SHA_A} 0644 06 a\n",
            f"{SHA_A} 0644 -1 a\n",
            f"{SHA_A} 0644 6\n",
            f"{SHA_A} 0644 6 \n",
            f"{SHA_A}  0644 6 a\n",
            f" {SHA_A} 0644 6 a\n",
            f"{SHA_A.upper()} 0644 6 a\n",
            f"{SHA_A[:-1]} 0644 6 a\n",
            f"{SHA_A} 0644 6 /a\n",
            f"{SHA_A} 0644 6 a/../b\n",
            f"{SHA_A} 0644 6 a\tb\n",
            f"{SHA_A} 0644 6 a\x85b\n",
            f"{SHA_A} 0644 \N{FULLWIDTH DIGIT SIX} a\n",
        ]
        for text in bad_texts:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_unsorted_and_duplicate_records(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "^line 2: paths must be sorted"):
            parse_index(f"{SHA_A} 0644 6 b\n{SHA_A} 0644 6 a\n")
        with self.assertRaisesRegex(DigestIndexError, "^line 2: paths must be sorted"):
            parse_index(f"{SHA_A} 0644 6 a\n{SHA_B} 0644 5 a\n")

    def test_error_names_line_not_contents(self) -> None:
        with self.assertRaises(DigestIndexError) as ctx:
            parse_index(f"{SHA_A} 0644 6 a\nhunter2\n")
        self.assertEqual(str(ctx.exception), "line 2: malformed record")

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            parse_index(b"")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_index([])  # type: ignore[arg-type]


class TestIgnorePatterns(unittest.TestCase):
    def test_matching(self) -> None:
        self.assertTrue(is_ignored("a/b/c.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build", ["build"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("x/docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("docs/sub/a.md", ["docs/*.md"]))
        self.assertTrue(is_ignored("docs/sub/a.md", ["docs/*/a.md"]))
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a.txt", []))

    def test_validation(self) -> None:
        self.assertEqual(validate_ignore_patterns(["*.pyc", "a/b"]), ("*.pyc", "a/b"))
        self.assertEqual(validate_ignore_patterns(()), ())
        for bad in ("", "/abs", "dir/", "a//b", "a\nb", "a\x00"):
            with self.subTest(pattern=bad), self.assertRaises(DigestIndexError):
                validate_ignore_patterns([bad])
        for bad in ("*.pyc", None, [1], {"*.pyc"}):
            with self.subTest(patterns=bad), self.assertRaises(TypeError):
                validate_ignore_patterns(bad)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("pkg/a.txt", b"alpha\n", 0o755)
        self.write("empty", b"")
        idx = build_index(self.root)
        self.assertEqual(
            idx,
            index(
                entry("b.txt", SHA_B, 0o644, 5),
                entry("empty", hashlib.sha256(b"").hexdigest(), 0o644, 0),
                entry("pkg/a.txt", SHA_A, 0o755, 6),
            ),
        )
        self.assertEqual(build_index(str(self.root)), idx)
        self.assertEqual(parse_index(format_index(idx)), idx)

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"x")
        self.write("skip.pyc", b"x")
        self.write("build/out.txt", b"x")
        self.write("src/build/kept.txt", b"x")
        self.write("docs/a.md", b"x")
        self.write("docs/sub/b.md", b"x")
        idx = build_index(self.root, ["*.pyc", "build", "docs/*.md"])
        self.assertEqual(idx.paths(), ("docs/sub/b.md", "keep.py"))
        idx = build_index(self.root, ["src/build"])
        self.assertNotIn("src/build/kept.txt", idx.paths())
        self.assertIn("build/out.txt", idx.paths())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real.txt", b"alpha\n")
        (self.root / "dir").mkdir()
        try:
            (self.root / "link.txt").symlink_to("real.txt")
            (self.root / "linkdir").symlink_to("dir", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_invalid_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")

    def test_invalid_ignore(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, "*.pyc")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [""])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)
        idx = index(entry("a"), entry("b", SHA_B))
        diff = diff_indexes(idx, idx)
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.identical)

    def test_added_removed_modified(self) -> None:
        old = index(entry("a"), entry("b", SHA_B), entry("gone", SHA_C))
        new = index(entry("a", SHA_C), entry("b", SHA_B), entry("z"), entry("new", SHA_B))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, ("new", "z"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("a",))
        self.assertFalse(diff.identical)

    def test_mode_changes(self) -> None:
        old = index(entry("a"), entry("b", SHA_B))
        new = index(entry("a", mode=0o755), entry("b", SHA_C, mode=0o600))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.mode_changed,
            (ModeChange("a", 0o644, 0o755), ModeChange("b", 0o644, 0o600)),
        )
        self.assertEqual(diff.modified, ("b",))
        unchecked = diff_indexes(old, new, check_modes=False)
        self.assertEqual(unchecked.mode_changed, ())
        self.assertEqual(unchecked.modified, ("b",))
        self.assertTrue(
            diff_indexes(index(entry("a")), index(entry("a", mode=0)), check_modes=False).identical
        )

    def test_rename_pairing(self) -> None:
        old = index(entry("old/a"), entry("old/b", SHA_B), entry("keep", SHA_C))
        new = index(entry("new/a", mode=0o755), entry("new/b", SHA_B), entry("keep", SHA_C))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename("old/a", "new/a", SHA_A), Rename("old/b", "new/b", SHA_B)),
        )
        self.assertEqual((diff.added, diff.removed, diff.modified), ((), (), ()))
        self.assertEqual(diff.mode_changed, (ModeChange("new/a", 0o644, 0o755),))

    def test_rename_pairing_with_duplicate_digests_is_deterministic(self) -> None:
        old = index(entry("c"), entry("a"), entry("b"))
        new = index(entry("y"), entry("x"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("a", "x", SHA_A), Rename("b", "y", SHA_A)))
        self.assertEqual(diff.removed, ("c",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff, diff_indexes(old, new))

    def test_surplus_added_with_same_digest(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("x"), entry("y"), entry("z", SHA_B)))
        self.assertEqual(diff.renamed, (Rename("a", "x", SHA_A),))
        self.assertEqual(diff.added, ("y", "z"))

    def test_kept_path_is_not_a_rename_source(self) -> None:
        old = index(entry("a"))
        new = index(entry("a"), entry("copy"))
        diff = diff_indexes(old, new)
        self.assertEqual((diff.renamed, diff.added), ((), ("copy",)))

    def test_rename_detection_disabled(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("b")), detect_renames=False)
        self.assertEqual((diff.removed, diff.added, diff.renamed), (("a",), ("b",), ()))

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes("", DigestIndex())  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            IndexDiff().added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
