import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_210 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    ModeViolation,
    build_index,
    canonical_json,
    check_modes,
    diff_indexes,
    index_digest,
    index_from_records,
    index_to_records,
    is_ignored,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


def record(**overrides: object) -> dict:
    base = {"path": "a.txt", "sha256": sha(b"x"), "size": 1, "mode": 0o644}
    base.update(overrides)
    return base


class FileEntryValidationTest(unittest.TestCase):
    def test_valid_entry(self) -> None:
        item = entry("dir/file.txt")
        self.assertEqual(item.path, "dir/file.txt")
        self.assertEqual(item.size, 1)

    def test_boundary_values_accepted(self) -> None:
        FileEntry("a", "0" * 64, 0, 0)
        FileEntry("a", "f" * 64, 2**40, 0o7777)

    def test_bad_paths_rejected(self) -> None:
        for path in [
            "",
            "/abs",
            "a//b",
            "a/",
            "./a",
            "a/./b",
            "../a",
            "a/..",
            "a\\b",
            "a\n",
            "a\x00b",
            "a\tb",
            "a\x7f",
            5,
            None,
        ]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                FileEntry(path, "0" * 64, 0, 0o644)  # type: ignore[arg-type]

    def test_bad_digests_rejected(self) -> None:
        for digest in ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64, "0" * 64 + "\n", b"0" * 64]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                FileEntry("a", digest, 0, 0o644)  # type: ignore[arg-type]

    def test_bad_sizes_rejected(self) -> None:
        for size in [-1, True, 1.0, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                FileEntry("a", "0" * 64, size, 0o644)  # type: ignore[arg-type]

    def test_bad_modes_rejected(self) -> None:
        for mode in [-1, 0o10000, False, 0.0, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                FileEntry("a", "0" * 64, 0, mode)  # type: ignore[arg-type]


class DigestIndexTest(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.entries, ())
        self.assertEqual(index_to_records(index), [])

    def test_entries_sorted_by_path(self) -> None:
        index = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual([e.path for e in index.entries], ["a", "a/z", "b"])

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a", b"1"), entry("a", b"2")))

    def test_non_tuple_or_bad_items_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class RecordsTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        records = [record(path="b"), record(path="a", mode=0o755)]
        index = index_from_records(records)
        self.assertEqual(index_to_records(index), sorted(records, key=lambda r: r["path"]))

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_malformed_records_rejected(self) -> None:
        bad_inputs = [
            "abc",
            None,
            5,
            {"path": "a"},
            ["not a mapping"],
            [{"path": "a", "sha256": "0" * 64, "size": 0}],
            [record(extra=1)],
            [record(path="../a")],
            [record(sha256="0" * 63)],
            [record(size=-1)],
            [record(mode=0o10000)],
            [record(), record()],
        ]
        for records in bad_inputs:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]

    def test_error_names_position_without_value(self) -> None:
        with self.assertRaises(DigestIndexError) as ctx:
            index_from_records([record(), record(path="b", sha256="hunter2")])
        self.assertIn("record 1", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))


class CanonicalTest(unittest.TestCase):
    def test_canonical_json_is_order_independent(self) -> None:
        one = DigestIndex((entry("a"), entry("b")))
        two = DigestIndex((entry("b"), entry("a")))
        self.assertEqual(canonical_json(one), canonical_json(two))
        self.assertEqual(index_digest(one), index_digest(two))

    def test_canonical_json_format(self) -> None:
        text = canonical_json(DigestIndex((entry("a"),)))
        self.assertNotIn(" ", text)
        self.assertEqual(json.loads(text)["version"], 1)
        self.assertEqual(index_digest(DigestIndex()), sha(canonical_json(DigestIndex()).encode()))

    def test_digest_changes_with_content(self) -> None:
        self.assertNotEqual(
            index_digest(DigestIndex((entry("a", b"1"),))),
            index_digest(DigestIndex((entry("a", b"2"),))),
        )


class IgnoreTest(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(is_ignored("x/y.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("pkg/__pycache__/m.py", ["__pycache__"]))
        self.assertTrue(is_ignored("build/out/a", ["build/*"]))
        self.assertFalse(is_ignored("src/build/a", ["build/*"]))
        self.assertFalse(is_ignored("a.py", ["*.pyc"]))
        self.assertFalse(is_ignored("a.py", []))
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_bad_patterns_rejected(self) -> None:
        for patterns in ["*.pyc", [""], [3], ["a\n"], {"*.pyc"}]:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)  # type: ignore[arg-type]

    def test_bad_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("/a", ["*"])


class BuildIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_builds_sorted_entries(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(self.root)
        self.assertEqual(
            index.entries,
            (
                FileEntry("a/empty", sha(b""), 0, 0o644),
                FileEntry("a/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                FileEntry("b.txt", sha(b"bee"), 3, 0o644),
            ),
        )

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("node_modules/pkg/index.js", b"n")
        os.symlink("keep.py", self.root / "node_modules" / "link")
        index = build_index(self.root, ignore=["*.pyc", "node_modules"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    def test_symlinks_rejected(self) -> None:
        self.write("target", b"t")
        os.symlink("target", self.root / "link")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_symlinked_directory_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "alias")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_bad_ignore_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")

    def test_deterministic(self) -> None:
        self.write("z", b"1")
        self.write("y/x", b"2")
        self.assertEqual(index_digest(build_index(self.root)), index_digest(build_index(self.root)))


class DiffTest(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = DigestIndex((entry("a"),))
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added_removed_modified_mode(self) -> None:
        old = DigestIndex((entry("gone", b"g"), entry("edit", b"1"), entry("exec", b"e")))
        new = DigestIndex((entry("new", b"n"), entry("edit", b"2"), entry("exec", b"e", 0o755)))
        diff = diff_indexes(old, new)
        self.assertEqual([e.path for e in diff.added], ["new"])
        self.assertEqual([e.path for e in diff.removed], ["gone"])
        self.assertEqual([(c.old.sha256, c.new.sha256) for c in diff.modified], [(sha(b"1"), sha(b"2"))])
        self.assertEqual([(c.old.mode, c.new.mode) for c in diff.mode_changed], [(0o644, 0o755)])
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_content_and_mode_change_counts_as_modified(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("a", b"1"),)), DigestIndex((entry("a", b"2", 0o755),))
        )
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old.txt", b"same", 0o644),))
        new = DigestIndex((entry("new.txt", b"same", 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(len(diff.renamed), 1)
        self.assertEqual((diff.renamed[0].old.path, diff.renamed[0].new.path), ("old.txt", "new.txt"))
        self.assertTrue(diff.renamed[0].mode_changed)

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((entry("b1", b"d"), entry("a1", b"d"), entry("c1", b"d")))
        new = DigestIndex((entry("z2", b"d"), entry("y2", b"d")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(p.old.path, p.new.path) for p in diff.renamed], [("a1", "y2"), ("b1", "z2")]
        )
        self.assertEqual([e.path for e in diff.removed], ["c1"])
        self.assertEqual(diff.added, ())

    def test_pair_renames_disabled(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("a", b"s"),)), DigestIndex((entry("b", b"s"),)), pair_renames=False
        )
        self.assertEqual(diff.renamed, ())
        self.assertEqual([e.path for e in diff.added], ["b"])
        self.assertEqual([e.path for e in diff.removed], ["a"])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]


class CheckModesTest(unittest.TestCase):
    def test_default_allowed_modes(self) -> None:
        index = DigestIndex((entry("ok"), entry("exec", mode=0o755), entry("wide", mode=0o777)))
        self.assertEqual(check_modes(index), (ModeViolation("wide", 0o777),))

    def test_custom_allowed_and_empty_index(self) -> None:
        index = DigestIndex((entry("b", mode=0o600), entry("a", mode=0o644)))
        self.assertEqual(check_modes(index, [0o600]), (ModeViolation("a", 0o644),))
        self.assertEqual(check_modes(DigestIndex()), ())

    def test_invalid_allowed(self) -> None:
        for allowed in [[], [-1], [0o10000], [True], [1, True], [0, 0.0], ["644"], "644", None]:
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            check_modes([], [0o644])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
