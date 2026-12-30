import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_120 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    find_mode_violations,
    is_ignored,
    parse_index,
    validate_ignore_patterns,
)

EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, digest=sha(data), size=len(data), mode=mode)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = entry("src/a.py", b"hello", 0o755)
        self.assertEqual(item.to_line(), f"0755 5 {sha(b'hello')} src/a.py")

    def test_boundary_values(self) -> None:
        IndexEntry("a", EMPTY_DIGEST, 0, 0)
        IndexEntry("a", EMPTY_DIGEST, 0, 0o7777)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", " a", "a ", "a\0", "a\x0bb", "a b", "a\x7fb", 7):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, EMPTY_DIGEST, 0, 0o644)

    def test_rejects_bad_digest(self) -> None:
        for digest in ("", "A" * 64, "a" * 63, "a" * 65, "g" * 64, EMPTY_DIGEST + "\n", None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0, 0o644)

    def test_rejects_bad_size_and_mode(self) -> None:
        for size in (-1, True, 1.0, "1", None):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_DIGEST, size, 0o644)
        for mode in (-1, 0o10000, True, "644", 0o644 * 1.0):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_DIGEST, 0, mode)


class TestDigestIndex(unittest.TestCase):
    def test_sorts_entries_and_serializes(self) -> None:
        index = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual([item.path for item in index.entries], ["a", "a/z", "b"])
        text = index.to_text()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text.count("\n"), 3)
        self.assertEqual(index.digest(), sha(text.encode()))

    def test_order_independent_digest(self) -> None:
        first = DigestIndex([entry("a"), entry("b", b"y")])
        second = DigestIndex([entry("b", b"y"), entry("a")])
        self.assertEqual(first, second)
        self.assertEqual(first.digest(), second.digest())

    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.to_text(), "")
        self.assertEqual(index.digest(), EMPTY_DIGEST)
        self.assertEqual(index.by_path(), {})

    def test_rejects_duplicates_and_bad_entries(self) -> None:
        for entries in ([entry("a"), entry("a", b"y")], ["a"], "abc", 5):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)


class TestParseIndex(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = DigestIndex([entry("a b/c.txt", b"1", 0o600), entry("z", b"", 0o755)])
        self.assertEqual(parse_index(index.to_text()), index)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_text(self) -> None:
        good = entry("a").to_line()
        later = entry("b").to_line()
        cases = [
            good,
            good + "\n\n",
            "\n",
            good + "\n" + good + "\n",
            later + "\n" + good + "\n",
            good.replace("0644", "644") + "\n",
            good.replace("0644", "0844") + "\n",
            good.replace(" 1 ", " 01 ") + "\n",
            good.replace(" 1 ", " -1 ") + "\n",
            good.replace(" 1 ", " ١ ") + "\n",
            good.replace(" a", "  a") + "\n",
            good + " \n",
            good.replace(" a", " /a") + "\n",
            good.replace(" a", " a/../b") + "\n",
            good + "\r\n",
            good.upper() + "\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")


class TestIgnorePatterns(unittest.TestCase):
    def test_segment_and_path_patterns(self) -> None:
        patterns = ["*.pyc", "__pycache__", "docs/*.md"]
        self.assertTrue(is_ignored("a/b.pyc", patterns))
        self.assertTrue(is_ignored("pkg/__pycache__/x.py", patterns))
        self.assertTrue(is_ignored("docs/readme.md", patterns))
        self.assertFalse(is_ignored("docs/readme.txt", patterns))
        self.assertFalse(is_ignored("sub/docs/readme.md", patterns))
        self.assertFalse(is_ignored("a.py", patterns))

    def test_directory_path_pattern_covers_subtree(self) -> None:
        self.assertTrue(is_ignored("build/out/x.bin", ["build/out"]))
        self.assertFalse(is_ignored("build/other", ["build/out"]))

    def test_empty_patterns(self) -> None:
        self.assertFalse(is_ignored("a", []))
        self.assertEqual(validate_ignore_patterns([]), ())

    def test_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", [""], ["/abs"], ["a/"], ["a\nb"], ["../x"], [3], 3):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_patterns(patterns)


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_indexes_files_with_ignores(self) -> None:
        self.write("b.txt", b"bee")
        self.write("src/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("src/__pycache__/m.pyc", b"junk")
        self.write("empty", b"")
        index = build_index(self.root, ignore=["__pycache__"])
        self.assertEqual(
            index,
            DigestIndex(
                [
                    entry("b.txt", b"bee"),
                    entry("empty", b""),
                    entry("src/run.sh", b"#!/bin/sh\n", 0o755),
                ]
            ),
        )
        self.assertEqual(build_index(str(self.root), ignore=["__pycache__"]), index)

    def test_empty_directory(self) -> None:
        (self.root / "only_dirs" / "nested").mkdir(parents=True)
        self.assertEqual(build_index(self.root), DigestIndex())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlink_rejected_unless_ignored(self) -> None:
        self.write("target", b"t")
        try:
            os.symlink("target", self.root / "link")
        except OSError:
            self.skipTest("cannot create symlinks")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual(build_index(self.root, ignore=["link"]).by_path().keys(), {"target"})

    def test_rejects_bad_root_and_ignore(self) -> None:
        self.write("file", b"f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class TestModeViolations(unittest.TestCase):
    def test_reports_unexpected_modes(self) -> None:
        index = DigestIndex([entry("a", mode=0o644), entry("b", mode=0o600), entry("c", mode=0o777)])
        self.assertEqual([item.path for item in find_mode_violations(index)], ["b", "c"])
        self.assertEqual(find_mode_violations(index, [0o600, 0o644, 0o777]), ())
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(find_mode_violations(DigestIndex()), ())

    def test_rejects_bad_arguments(self) -> None:
        for allowed in ([], [0o10000], [-1], [True], "644", 0o644):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                find_mode_violations(DigestIndex(), allowed)
        with self.assertRaises(DigestIndexError):
            find_mode_violations("index")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = DigestIndex([entry("a")])
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertEqual(diff_indexes(DigestIndex(), DigestIndex()), IndexDiff())

    def test_added_removed_modified_mode_changed(self) -> None:
        old = DigestIndex([entry("keep"), entry("gone", b"g"), entry("edit", b"1"), entry("exec", b"e")])
        new = DigestIndex(
            [entry("keep"), entry("new", b"n"), entry("edit", b"2", 0o755), entry("exec", b"e", 0o755)]
        )
        result = diff_indexes(old, new)
        self.assertEqual(result.added, ("new",))
        self.assertEqual(result.removed, ("gone",))
        self.assertEqual(result.modified, ("edit",))
        self.assertEqual(result.mode_changed, (ModeChange("exec", 0o644, 0o755),))
        self.assertEqual(result.renamed, ())
        self.assertFalse(result.is_empty)

    def test_rename_pairing(self) -> None:
        old = DigestIndex([entry("a/one", b"same"), entry("b/two", b"same"), entry("old", b"moved")])
        new = DigestIndex(
            [entry("c/one", b"same"), entry("moved", b"moved", 0o755), entry("z", b"same"), entry("q", b"same")]
        )
        result = diff_indexes(old, new)
        self.assertEqual(
            result.renamed,
            (
                Rename("a/one", "c/one", sha(b"same"), 0o644, 0o644),
                Rename("b/two", "q", sha(b"same"), 0o644, 0o644),
                Rename("old", "moved", sha(b"moved"), 0o644, 0o755),
            ),
        )
        self.assertEqual(result.added, ("z",))
        self.assertEqual(result.removed, ())

    def test_rename_pairing_disabled(self) -> None:
        old = DigestIndex([entry("old", b"data")])
        new = DigestIndex([entry("new", b"data")])
        result = diff_indexes(old, new, pair_renames=False)
        self.assertEqual((result.added, result.removed, result.renamed), (("new",), ("old",), ()))

    def test_empty_files_not_paired(self) -> None:
        result = diff_indexes(DigestIndex([entry("old", b"")]), DigestIndex([entry("new", b"")]))
        self.assertEqual((result.added, result.removed, result.renamed), (("new",), ("old",), ()))

    def test_deterministic(self) -> None:
        old = DigestIndex([entry(f"o{i}", b"dup") for i in range(5)])
        new = DigestIndex([entry(f"n{i}", b"dup") for i in reversed(range(3))])
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        self.assertEqual(diff_indexes(old, new).removed, ("o3", "o4"))

    def test_rejects_bad_arguments(self) -> None:
        index = DigestIndex()
        for args, kwargs in (((index, "x"), {}), (([], index), {}), ((index, index), {"pair_renames": 1})):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(DigestIndexError):
                diff_indexes(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
