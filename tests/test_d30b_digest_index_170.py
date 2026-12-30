import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_170 import (
    DigestIndex,
    DigestIndexError,
    EntryPair,
    IndexDiff,
    IndexEntry,
    build_index,
    check_modes,
    diff_indexes,
    is_ignored,
    parse_index,
    validate_ignore_patterns,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, digest=sha(data), size=len(data), mode=mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_and_record(self) -> None:
        item = entry("dir/file name.txt", b"hello", 0o755)
        self.assertEqual(item.to_record(), f"{sha(b'hello')} 0755 5 dir/file name.txt")

    def test_is_frozen(self) -> None:
        item = entry("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.path = "b"  # type: ignore[misc]

    def test_mode_and_size_boundaries(self) -> None:
        self.assertEqual(entry("a", b"", 0).mode, 0)
        self.assertEqual(IndexEntry("a", sha(b""), 0, 0o7777).to_record()[65:69], "7777")

    def test_rejects_bad_paths(self) -> None:
        for path in [
            "",
            "/abs",
            "a//b",
            "a/",
            "./a",
            "a/../b",
            "..",
            "a\\b",
            "a\nb",
            "a\n",
            "a\x00",
            "tab\there",
            "a\x7f",
            "a\x85",
            "a\udcff",
            None,
            1,
        ]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, sha(b""), 0, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", None]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_sizes_and_modes(self) -> None:
        for size in [-1, True, 1.0, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", sha(b""), size, 0o644)  # type: ignore[arg-type]
        for mode in [-1, 0o10000, False, 420.0, "0644", None]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", sha(b""), 0, mode)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.to_text(), "")
        self.assertEqual(empty.fingerprint(), sha(b""))
        self.assertEqual(DigestIndex.from_entries([]), empty)

    def test_from_entries_sorts_by_path(self) -> None:
        built = index(entry("b"), entry("a/z"), entry("a"))
        self.assertEqual([item.path for item in built.entries], ["a", "a/z", "b"])

    def test_from_entries_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", b"y"))
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries(["a"])  # type: ignore[list-item]

    def test_constructor_requires_sorted_unique_tuple(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_text_round_trip_and_fingerprint(self) -> None:
        built = index(entry("b c", b"two", 0o600), entry("a", b"one", 0o755))
        text = built.to_text()
        self.assertEqual(
            text,
            f"{sha(b'one')} 0755 3 a\n{sha(b'two')} 0600 3 b c\n",
        )
        self.assertEqual(parse_index(text), built)
        self.assertEqual(built.fingerprint(), sha(text.encode()))


class TestParseIndex(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_records(self) -> None:
        digest = sha(b"")
        good = f"{digest} 0644 0 a\n"
        for text in [
            good.rstrip("\n"),
            "\n",
            good + "\n",
            good + good,
            f"{digest} 0644 0 b\n{digest} 0644 0 a\n",
            f"{digest} 644 0 a\n",
            f"{digest} 0844 0 a\n",
            f"{digest} 10644 0 a\n",
            f"{digest} 0644 01 a\n",
            f"{digest} 0644 -1 a\n",
            f"{digest}  0644 0 a\n",
            f"{digest} 0644 0 \n",
            f"{digest} 0644 0 /a\n",
            f"{digest} 0644 0 a/\n",
            f"{digest} 0644 0 a\r\n",
            f"{digest.upper()} 0644 0 a\n",
            f" {digest} 0644 0 a\n",
        ]:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_error_reports_line_number(self) -> None:
        text = f"{sha(b'')} 0644 0 a\n{sha(b'')} 0644 0 b/../c\n"
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(text)


class TestIgnorePatterns(unittest.TestCase):
    def test_matches_path_or_parent_directory(self) -> None:
        self.assertTrue(is_ignored("build/out/a.o", ["build"]))
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/node_modules/b.js", ["*/node_modules"]))
        self.assertFalse(is_ignored("rebuild/a", ["build"]))
        self.assertFalse(is_ignored("src/X.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a", []))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in [["/abs"], ["dir/"], [""], ["a//b"], ["../x"], ["a\\*"], ["x\n"], [1]]:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_patterns(patterns)  # type: ignore[arg-type]
        for patterns in ["*.pyc", None, {"*.pyc"}]:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_patterns(patterns)  # type: ignore[arg-type]

    def test_is_ignored_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("/a", ["a"])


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

    def test_indexes_files_with_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        built = build_index(str(self.root))
        self.assertEqual(
            built,
            index(
                entry("a/empty", b""),
                entry("a/run.sh", b"#!/bin/sh\n", 0o755),
                entry("b.txt", b"bee"),
            ),
        )

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("skip.pyc", b"s")
        self.write("build/out.bin", b"o")
        self.write("src/cache/x", b"c")
        built = build_index(self.root, ignore=["*.pyc", "build", "src/cache"])
        self.assertEqual([item.path for item in built.entries], ["keep.py"])

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big", data)
        self.assertEqual(build_index(self.root).entries[0].digest, sha(data))

    def test_rejects_missing_root_and_file_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        self.write("file", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")

    def test_rejects_symlinks_unless_ignored(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to("target")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual(len(build_index(self.root, ignore=["link"]).entries), 1)

    def test_rejects_directory_symlinks(self) -> None:
        (self.root / "real").mkdir()
        (self.root / "linkdir").symlink_to("real", target_is_directory=True)
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_rejects_unrepresentable_file_names(self) -> None:
        self.write("bad\nname", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_rejects_bad_ignore_patterns(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/abs"])


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes_in_order(self) -> None:
        built = index(entry("c", mode=0o777), entry("a", mode=0o644), entry("b", mode=0o4755))
        violations = check_modes(built, {0o644, 0o755})
        self.assertEqual([item.path for item in violations], ["b", "c"])

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(check_modes(DigestIndex(), [0o644]), ())

    def test_rejects_bad_allowed_modes(self) -> None:
        for allowed in [[], [-1], [0o10000], [True], ["0644"], "0644", None]:
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed)  # type: ignore[arg-type]

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes([], [0o644])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        same = index(entry("a"), entry("b", b"y"))
        self.assertEqual(diff_indexes(same, same), IndexDiff())

    def test_classifies_changes(self) -> None:
        before = index(
            entry("gone", b"gone"),
            entry("edit", b"v1"),
            entry("chmod", b"c", 0o644),
            entry("old/name", b"moved"),
            entry("same", b"s"),
        )
        after = index(
            entry("new", b"new"),
            entry("edit", b"v2", 0o755),
            entry("chmod", b"c", 0o755),
            entry("new/name", b"moved"),
            entry("same", b"s"),
        )
        diff = diff_indexes(before, after)
        self.assertEqual(diff.added, (entry("new", b"new"),))
        self.assertEqual(diff.removed, (entry("gone", b"gone"),))
        self.assertEqual(
            diff.modified, (EntryPair(entry("edit", b"v1"), entry("edit", b"v2", 0o755)),)
        )
        self.assertEqual(
            diff.mode_changed,
            (EntryPair(entry("chmod", b"c", 0o644), entry("chmod", b"c", 0o755)),),
        )
        self.assertEqual(
            diff.renamed, (EntryPair(entry("old/name", b"moved"), entry("new/name", b"moved")),)
        )
        self.assertFalse(diff.is_empty)

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("b")), detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, (entry("b"),))
        self.assertEqual(diff.removed, (entry("a"),))

    def test_rename_keeps_mode_change(self) -> None:
        diff = diff_indexes(index(entry("a", mode=0o644)), index(entry("b", mode=0o755)))
        self.assertEqual(diff.renamed, (EntryPair(entry("a"), entry("b", mode=0o755)),))

    def test_duplicate_content_pairs_in_path_order_with_surplus(self) -> None:
        before = index(entry("r2"), entry("r1"), entry("r3"))
        after = index(entry("n2"), entry("n1"))
        diff = diff_indexes(before, after)
        self.assertEqual(
            diff.renamed,
            (EntryPair(entry("r1"), entry("n1")), EntryPair(entry("r2"), entry("n2"))),
        )
        self.assertEqual(diff.removed, (entry("r3"),))
        self.assertEqual(diff.added, ())

    def test_empty_files_are_not_paired_as_renames(self) -> None:
        diff = diff_indexes(index(entry("a", b"")), index(entry("b", b"")))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, (entry("a", b""),))
        self.assertEqual(diff.added, (entry("b", b""),))

    def test_diff_is_deterministic_regardless_of_input_order(self) -> None:
        items = [entry(f"f{number}", bytes([number])) for number in range(5)]
        first = diff_indexes(index(*items), DigestIndex())
        second = diff_indexes(index(*reversed(items)), DigestIndex())
        self.assertEqual(first, second)
        self.assertEqual([item.path for item in first.removed], [f"f{n}" for n in range(5)])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
