import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_180 import (
    MAX_PATH_LENGTH,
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
    scan_tree,
    validate_globs,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), len(data), mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


BAD_PATHS = [
    "",
    "/abs",
    "trailing/",
    "a//b",
    "./a",
    "a/./b",
    "../a",
    "a/..",
    "back\\slash",
    "nul\x00",
    "new\nline",
    "trailing\n",
    "tab\t",
    "del\x7f",
    "c1\x85",
    "x" * (MAX_PATH_LENGTH + 1),
]


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_and_boundaries(self) -> None:
        self.assertEqual(IndexEntry("a", EMPTY_SHA, 0, 0o644).size, 0)
        self.assertEqual(IndexEntry("x" * MAX_PATH_LENGTH, EMPTY_SHA, 0, 0o755).mode, 0o755)
        self.assertEqual(IndexEntry("dir/with space/é.txt", EMPTY_SHA, 1, 0o644).path, "dir/with space/é.txt")

    def test_rejects_bad_paths(self) -> None:
        for path in [*BAD_PATHS, None, 3, b"a"]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, EMPTY_SHA, 0, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_digest_size_and_mode(self) -> None:
        cases = [
            {"sha256": EMPTY_SHA.upper()},
            {"sha256": EMPTY_SHA[:-1]},
            {"sha256": EMPTY_SHA + "0"},
            {"sha256": EMPTY_SHA + "\n"},
            {"sha256": None},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"size": "1"},
            {"mode": 0o600},
            {"mode": 0o100644},
            {"mode": 420.0},
            {"mode": "644"},
        ]
        for overrides in cases:
            kwargs = {"path": "a", "sha256": EMPTY_SHA, "size": 0, "mode": 0o644, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(DigestIndexError):
                IndexEntry(**kwargs)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(DigestIndex().entries, ())
        self.assertEqual(DigestIndex.from_entries([]).paths(), ())

    def test_from_entries_sorts(self) -> None:
        result = index(entry("b"), entry("a/z"), entry("a.txt"))
        self.assertEqual(result.paths(), ("a.txt", "a/z", "b"))

    def test_rejects_unsorted_duplicate_and_conflicting_entries(self) -> None:
        cases = [
            (entry("b"), entry("a")),
            (entry("a"), entry("a", b"y")),
            (entry("a"), entry("a/b")),
            (entry("a/b"), entry("a/b/c")),
        ]
        for entries in cases:
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)

    def test_rejects_wrong_container_or_items(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries(["a"])  # type: ignore[list-item]


class TestGlobs(unittest.TestCase):
    def test_segment_glob_matches_at_any_depth(self) -> None:
        self.assertTrue(is_ignored("build/out.o", ["build"]))
        self.assertTrue(is_ignored("src/build/out.o", ["build"]))
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertFalse(is_ignored("builder/x", ["build"]))
        self.assertFalse(is_ignored("src/x.py", ["*.pyc"]))

    def test_anchored_globs(self) -> None:
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("src/docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("docs/sub/a.md", ["docs/*.md"]))
        self.assertTrue(is_ignored("docs/sub/a.md", ["docs/**/*.md"]))
        self.assertTrue(is_ignored("docs/a.md", ["docs/**/*.md"]))
        self.assertTrue(is_ignored("a/b/c/cache/x", ["**/cache"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("README.MD", ["*.md"]))

    def test_empty_globs(self) -> None:
        self.assertEqual(validate_globs([]), ())
        self.assertFalse(is_ignored("a", []))

    def test_rejects_bad_globs(self) -> None:
        for pattern in [*BAD_PATHS, None, 7]:
            with self.subTest(pattern=pattern), self.assertRaises(DigestIndexError):
                validate_globs([pattern])  # type: ignore[list-item]
        for ignore in ("*.pyc", None, {"a"}):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                validate_globs(ignore)  # type: ignore[arg-type]

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", ["*"])


class TestBuildIndex(unittest.TestCase):
    def test_hashes_records_in_canonical_order(self) -> None:
        result = build_index(
            [
                {"path": "src/b.py", "content": b"bee", "mode": 0o644},
                {"path": "run.sh", "content": b"#!/bin/sh\n", "mode": 0o755},
                {"path": "empty", "content": b"", "mode": 0o644},
            ]
        )
        self.assertEqual(
            result.entries,
            (
                IndexEntry("empty", EMPTY_SHA, 0, 0o644),
                IndexEntry("run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                IndexEntry("src/b.py", sha(b"bee"), 3, 0o644),
            ),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())
        self.assertEqual(build_index(iter(())), DigestIndex())

    def test_ignore_globs_drop_paths(self) -> None:
        records = [
            {"path": "keep.py", "content": b"k", "mode": 0o644},
            {"path": "pkg/__pycache__/m.pyc", "content": b"c", "mode": 0o644},
            {"path": "node_modules/x/index.js", "content": b"j", "mode": 0o644},
        ]
        result = build_index(records, ignore=["__pycache__", "node_modules"])
        self.assertEqual(result.paths(), ("keep.py",))

    def test_order_independent(self) -> None:
        records = [{"path": p, "content": p.encode(), "mode": 0o644} for p in ("c", "a", "b/d")]
        self.assertEqual(build_index(records), build_index(list(reversed(records))))

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "content": b"x", "mode": 0o644}
        cases = [
            ["not a mapping"],
            [{"path": "a", "content": b"x"}],
            [{**good, "extra": 1}],
            [{**good, "content": "text"}],
            [{**good, "content": bytearray(b"x")}],
            [{**good, "content": None}],
            [{**good, "path": "/a"}],
            [{**good, "path": "a/../b"}],
            [{**good, "mode": 0o777}],
            [{**good, "mode": True}],
            [good, good],
            [good, {**good, "path": "a/b"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_validates_ignored_records_too(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([{"path": "skip", "content": "text", "mode": 0o644}], ignore=["skip"])

    def test_rejects_non_iterable_records(self) -> None:
        for records in (None, "abc", b"abc", {"path": "a", "content": b"", "mode": 0o644}, 5):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)  # type: ignore[arg-type]


class TestScanTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_scans_files_and_modes(self) -> None:
        self.write("src/app.py", b"print(1)\n")
        self.write("bin/tool", b"#!/bin/sh\n", 0o750)
        self.write("empty.txt", b"")
        result = scan_tree(self.root)
        self.assertEqual(
            result.entries,
            (
                IndexEntry("bin/tool", sha(b"#!/bin/sh\n"), 10, 0o755),
                IndexEntry("empty.txt", EMPTY_SHA, 0, 0o644),
                IndexEntry("src/app.py", sha(b"print(1)\n"), 9, 0o644),
            ),
        )

    def test_matches_build_index(self) -> None:
        self.write("a/b.txt", b"hello")
        expected = build_index([{"path": "a/b.txt", "content": b"hello", "mode": 0o644}])
        self.assertEqual(scan_tree(str(self.root)), expected)

    def test_empty_directory(self) -> None:
        self.assertEqual(scan_tree(self.root), DigestIndex())

    def test_ignore_prunes_directories_and_files(self) -> None:
        self.write("keep.py", b"k")
        self.write(".git/HEAD", b"ref")
        self.write("pkg/m.pyc", b"c")
        os.symlink(self.root / "keep.py", self.root / "pkg" / "link")
        result = scan_tree(self.root, ignore=[".git", "*.pyc", "pkg/link"])
        self.assertEqual(result.paths(), ("keep.py",))

    def test_rejects_symlinks(self) -> None:
        self.write("target", b"t")
        os.symlink(self.root / "target", self.root / "link")
        with self.assertRaises(DigestIndexError):
            scan_tree(self.root)

    def test_rejects_symlinked_directory(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaises(DigestIndexError):
            scan_tree(self.root)

    def test_rejects_missing_root_and_bad_globs(self) -> None:
        with self.assertRaises(DigestIndexError):
            scan_tree(self.root / "missing")
        self.write("file", b"")
        with self.assertRaises(DigestIndexError):
            scan_tree(self.root / "file")
        with self.assertRaises(DigestIndexError):
            scan_tree(self.root, ignore=["/abs"])


class TestCanonicalText(unittest.TestCase):
    def test_round_trip(self) -> None:
        original = index(entry("b c/d.txt", b"d"), entry("a", b"", 0o755))
        text = format_index(original)
        self.assertEqual(
            text,
            f"{EMPTY_SHA} 755 0 a\n{sha(b'd')} 644 1 b c/d.txt\n",
        )
        self.assertEqual(parse_index(text), original)

    def test_empty(self) -> None:
        self.assertEqual(format_index(DigestIndex()), "")
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_text(self) -> None:
        line = f"{EMPTY_SHA} 644 0 a"
        cases = [
            line,
            line + "\n\n",
            "\n",
            line + "\r\n",
            f"{EMPTY_SHA.upper()} 644 0 a\n",
            f"{EMPTY_SHA} 600 0 a\n",
            f"{EMPTY_SHA} 0644 0 a\n",
            f"{EMPTY_SHA} 644 00 a\n",
            f"{EMPTY_SHA} 644 -1 a\n",
            f"{EMPTY_SHA} 644 0\n",
            f"{EMPTY_SHA}  644 0 a\n",
            f"{EMPTY_SHA} 644 0 /a\n",
            f"{EMPTY_SHA} 644 0 a/\n",
            f"{EMPTY_SHA} 644 0 b\n{EMPTY_SHA} 644 0 a\n",
            f"{line}\n{line}\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            format_index([])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        empty = diff_indexes(DigestIndex(), DigestIndex())
        self.assertEqual(empty, IndexDiff((), (), (), (), ()))
        self.assertTrue(empty.identical)
        same = index(entry("a"), entry("b/c", b"y"))
        self.assertTrue(diff_indexes(same, same).identical)

    def test_added_removed_modified_and_mode_changes(self) -> None:
        old = index(entry("gone", b"1"), entry("edit", b"old"), entry("chmod", b"s"))
        new = index(entry("fresh", b"2"), entry("edit", b"new"), entry("chmod", b"s", 0o755))
        result = diff_indexes(old, new)
        self.assertEqual(result.added, ("fresh",))
        self.assertEqual(result.removed, ("gone",))
        self.assertEqual(result.modified, ("edit",))
        self.assertEqual(result.renamed, ())
        self.assertEqual(result.mode_changes, (ModeChange("chmod", 0o644, 0o755),))
        self.assertFalse(result.identical)

    def test_modified_with_mode_change(self) -> None:
        result = diff_indexes(index(entry("a", b"1")), index(entry("a", b"2", 0o755)))
        self.assertEqual(result.modified, ("a",))
        self.assertEqual(result.mode_changes, (ModeChange("a", 0o644, 0o755),))

    def test_rename_pairing(self) -> None:
        old = index(entry("old/name.py", b"body"))
        new = index(entry("new/name.py", b"body", 0o755))
        result = diff_indexes(old, new)
        self.assertEqual(result.renamed, (Rename("old/name.py", "new/name.py", sha(b"body")),))
        self.assertEqual(result.added, ())
        self.assertEqual(result.removed, ())
        self.assertEqual(result.mode_changes, (ModeChange("new/name.py", 0o644, 0o755),))

    def test_duplicate_contents_pair_in_sorted_order(self) -> None:
        old = index(entry("b", b"same"), entry("a", b"same"), entry("c", b"same"))
        new = index(entry("z", b"same"), entry("y", b"same"))
        result = diff_indexes(old, new)
        self.assertEqual(
            result.renamed,
            (Rename("a", "y", sha(b"same")), Rename("b", "z", sha(b"same"))),
        )
        self.assertEqual(result.removed, ("c",))
        self.assertEqual(result.added, ())

    def test_unchanged_copy_is_not_a_rename(self) -> None:
        old = index(entry("a", b"same"))
        new = index(entry("a", b"same"), entry("copy", b"same"))
        result = diff_indexes(old, new)
        self.assertEqual((result.added, result.renamed), (("copy",), ()))

    def test_is_deterministic(self) -> None:
        old = index(entry("x", b"1"), entry("y", b"2"))
        new = index(entry("y", b"3"), entry("w", b"1"))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        reversed_old = DigestIndex.from_entries(reversed(old.entries))
        self.assertEqual(diff_indexes(reversed_old, new), diff_indexes(old, new))

    def test_rejects_non_index_arguments(self) -> None:
        for old, new in ((None, DigestIndex()), (DigestIndex(), []), ("", "")):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
