import hashlib
import unittest

from repo_ready.d30b_digest_index_080 import (
    MODE_EXECUTABLE,
    MODE_REGULAR,
    MODE_SYMLINK,
    Change,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    Rename,
    build_index,
    diff_indexes,
    format_index,
    index_digest,
    is_ignored,
    parse_index,
    validate_path,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


EMPTY_SHA = sha(b"")
A = sha(b"a")
B = sha(b"b")
C = sha(b"c")


class TestValidatePath(unittest.TestCase):
    def test_accepts_clean_paths(self) -> None:
        for path in ("a", "src/pkg/mod.py", ".gitignore", "dir/.hidden", "a b/c d.txt", "x..y"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/./b", "../a", "a/..", "a\\b", " a", "a ", "a\nb", "a\tb", "a\x00", "a\x85b", "a\N{LINE SEPARATOR}b", None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                validate_path(path)


class TestIndexEntry(unittest.TestCase):
    def test_defaults_to_regular_mode(self) -> None:
        self.assertEqual(IndexEntry("a", A).mode, MODE_REGULAR)

    def test_rejects_bad_fields(self) -> None:
        cases = [
            ("", A, MODE_REGULAR),
            ("a", A.upper(), MODE_REGULAR),
            ("a", A[:-1], MODE_REGULAR),
            ("a", A + "0", MODE_REGULAR),
            ("a", A[:-1] + "g", MODE_REGULAR),
            ("a", A + "\n", MODE_REGULAR),
            ("a", None, MODE_REGULAR),
            ("a", A, 0o100666),
            ("a", A, 0o040000),
            ("a", A, 0),
            ("a", A, True),
            ("a", A, "100644"),
            ("a", A, 33188.0),
        ]
        for path, digest, mode in cases:
            with self.subTest(path=path, digest=digest, mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry(path, digest, mode)


class TestIsIgnored(unittest.TestCase):
    def test_segment_patterns_match_any_segment(self) -> None:
        self.assertTrue(is_ignored("pkg/__pycache__/m.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("pkg/m.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build", ["build"]))
        self.assertFalse(is_ignored("rebuild/x", ["build"]))
        self.assertFalse(is_ignored("a.PYC", ["*.pyc"]))

    def test_slash_patterns_match_whole_path(self) -> None:
        self.assertTrue(is_ignored("docs/api/index.html", ["docs/*"]))
        self.assertFalse(is_ignored("src/docs/x", ["docs/*"]))
        self.assertTrue(is_ignored("src/gen/a.py", ["src/gen/?.py"]))

    def test_no_patterns(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in (["", "a"], ["  "], ["a\n"], [None], "*.pyc", [b"*"]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)


class TestBuildIndex(unittest.TestCase):
    def test_hashes_and_sorts(self) -> None:
        index = build_index(
            [
                ("z.sh", b"c", MODE_EXECUTABLE),
                ("a/b.txt", b"a", MODE_REGULAR),
                ("link", bytearray(b"b"), MODE_SYMLINK),
            ]
        )
        self.assertEqual(
            index,
            (
                IndexEntry("a/b.txt", A, MODE_REGULAR),
                IndexEntry("link", B, MODE_SYMLINK),
                IndexEntry("z.sh", C, MODE_EXECUTABLE),
            ),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(build_index([]), ())
        self.assertEqual(build_index([("empty", b"", MODE_REGULAR)]), (IndexEntry("empty", EMPTY_SHA),))

    def test_order_independent(self) -> None:
        records = [("b", b"1", MODE_REGULAR), ("a", b"2", MODE_REGULAR), ("c", b"3", MODE_EXECUTABLE)]
        self.assertEqual(build_index(records), build_index(list(reversed(records))))

    def test_ignore_globs(self) -> None:
        index = build_index(
            [("keep.py", b"a", MODE_REGULAR), ("x.pyc", b"b", MODE_REGULAR), ("dist/out", b"c", MODE_REGULAR)],
            ignore=["*.pyc", "dist"],
        )
        self.assertEqual([e.path for e in index], ["keep.py"])

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [("a", b"x")],
            [("a", b"x", MODE_REGULAR, "extra")],
            [["a", b"x", MODE_REGULAR]],
            ["a"],
            [None],
            [("a", "text", MODE_REGULAR)],
            [("a", b"x", 0o644)],
            [("a", b"x", False)],
            [("/a", b"x", MODE_REGULAR)],
            [("a", b"x", MODE_REGULAR), ("a", b"y", MODE_REGULAR)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_ignored_records_are_still_validated(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([("x.pyc", b"x", 0o777)], ignore=["*.pyc"])
        with self.assertRaises(DigestIndexError):
            build_index([("x.pyc", b"x", MODE_REGULAR), ("x.pyc", b"y", MODE_REGULAR)], ignore=["*.pyc"])

    def test_rejects_bad_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([], ignore="*.pyc")


class TestFormatAndParse(unittest.TestCase):
    INDEX = (IndexEntry("a b.txt", A), IndexEntry("bin/run", B, MODE_EXECUTABLE), IndexEntry("l", C, MODE_SYMLINK))

    def test_canonical_text(self) -> None:
        text = format_index(list(reversed(self.INDEX)))
        self.assertEqual(text, f"{A} 100644 a b.txt\n{B} 100755 bin/run\n{C} 120000 l\n")
        self.assertEqual(parse_index(text), self.INDEX)

    def test_empty(self) -> None:
        self.assertEqual(format_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_format_rejects_bad_index(self) -> None:
        for entries in ([("a", A, MODE_REGULAR)], [IndexEntry("a", A), IndexEntry("a", B)], "abc"):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                format_index(entries)

    def test_parse_rejects_malformed_text(self) -> None:
        good = f"{A} 100644 a\n"
        cases = [
            good.rstrip("\n"),
            good + "\n",
            "\n",
            good + good,
            f"{B} 100644 b\n{A} 100644 a\n",
            f"{A}  100644 a\n",
            f"{A} 100644  a\n",
            f"{A} 100644 a\r\n",
            f"{A} 100644\n",
            f"{A} 644 a\n",
            f"{A} 1006440 a\n",
            f"{A} 100666 a\n",
            f"{A} 100648 a\n",
            f"{A.upper()} 100644 a\n",
            f"{A[:-1]} 100644 a\n",
            f"{A} 100644 /a\n",
            f"{A} 100644 a/../b\n",
            f" {A} 100644 a\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")

    def test_index_digest_is_stable(self) -> None:
        self.assertEqual(index_digest([]), EMPTY_SHA)
        self.assertEqual(index_digest(self.INDEX), sha(format_index(self.INDEX).encode()))
        self.assertEqual(index_digest(self.INDEX), index_digest(list(reversed(self.INDEX))))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = (IndexEntry("a", A),)
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertEqual(diff_indexes([], []), IndexDiff())

    def test_all_categories(self) -> None:
        old = [
            IndexEntry("same", A),
            IndexEntry("edit", A),
            IndexEntry("chmod", B),
            IndexEntry("gone", C),
            IndexEntry("old_name", B, MODE_EXECUTABLE),
        ]
        new = [
            IndexEntry("same", A),
            IndexEntry("edit", B, MODE_EXECUTABLE),
            IndexEntry("chmod", B, MODE_EXECUTABLE),
            IndexEntry("fresh", sha(b"new")),
            IndexEntry("new_name", B, MODE_EXECUTABLE),
        ]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (IndexEntry("fresh", sha(b"new")),))
        self.assertEqual(diff.removed, (IndexEntry("gone", C),))
        self.assertEqual(diff.modified, (Change(IndexEntry("edit", A), IndexEntry("edit", B, MODE_EXECUTABLE)),))
        self.assertEqual(diff.modified[0].path, "edit")
        self.assertEqual(diff.mode_changed, (Change(IndexEntry("chmod", B), IndexEntry("chmod", B, MODE_EXECUTABLE)),))
        self.assertEqual(diff.renamed, (Rename("old_name", "new_name", B, MODE_EXECUTABLE),))
        self.assertFalse(diff.is_empty)

    def test_rename_requires_equal_mode(self) -> None:
        diff = diff_indexes([IndexEntry("a", A)], [IndexEntry("b", A, MODE_EXECUTABLE)])
        self.assertEqual(diff.renamed, ())
        self.assertEqual([e.path for e in diff.removed], ["a"])
        self.assertEqual([e.path for e in diff.added], ["b"])

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = [IndexEntry("old2", A), IndexEntry("old1", A), IndexEntry("old3", A)]
        new = [IndexEntry("new_b", A), IndexEntry("new_a", A)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old1", "new_a", A, MODE_REGULAR), Rename("old2", "new_b", A, MODE_REGULAR)))
        self.assertEqual(diff.removed, (IndexEntry("old3", A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff, diff_indexes(list(reversed(old)), list(reversed(new))))

    def test_one_sided(self) -> None:
        index = (IndexEntry("a", A), IndexEntry("b", B))
        self.assertEqual(diff_indexes([], index).added, index)
        self.assertEqual(diff_indexes(index, []).removed, index)

    def test_rejects_bad_indexes(self) -> None:
        cases = [
            ([IndexEntry("a", A), IndexEntry("a", B)], []),
            ([], [IndexEntry("a", A), IndexEntry("a", A)]),
            ([("a", A, MODE_REGULAR)], []),
            ([], "a"),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)


if __name__ == "__main__":
    unittest.main()
