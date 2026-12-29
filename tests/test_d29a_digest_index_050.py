"""Unit tests for repo_ready.d29a_digest_index_050."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_050 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    PathChange,
    RenamePair,
    build_index,
    diff_indexes,
    find_mode_violations,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()
H_Z = "0" * 64


def fe(path: str, sha: str = H_A, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
        return path


class TestFileEntryValidation(unittest.TestCase):
    def test_valid_entry(self) -> None:
        entry = fe("pkg/a.txt", H_A, 0o755)
        self.assertEqual((entry.path, entry.sha256, entry.mode), ("pkg/a.txt", H_A, 0o755))

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(b"a.txt", H_A, 0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry(["a.txt"], H_A, 0o644)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", H_A, 0o644)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("/etc/passwd", H_A, 0o644)

    def test_parent_and_dot_segments_rejected(self) -> None:
        for bad in ("../a", "a/../b", "./a", "a//b", "a/", "a\\b", "a\x00b"):
            with self.subTest(path=bad):
                with self.assertRaises(DigestIndexError):
                    FileEntry(bad, H_A, 0o644)

    def test_sha_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", ["x"], 0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", None, 0o644)  # type: ignore[arg-type]

    def test_sha_must_be_64_lowercase_hex(self) -> None:
        for bad in ("", "abc", H_A.upper(), H_A + "0", H_A[:-1] + "g"):
            with self.subTest(sha=bad):
                with self.assertRaises(DigestIndexError):
                    FileEntry("a", bad, 0o644)

    def test_mode_must_be_int_not_bool(self) -> None:
        for bad in ("644", 420.0, None, True):
            with self.subTest(mode=bad):
                with self.assertRaises(TypeError):
                    FileEntry("a", H_A, bad)  # type: ignore[arg-type]

    def test_mode_range_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", H_A, 0).mode, 0)
        self.assertEqual(FileEntry("a", H_A, 0o7777).mode, 0o7777)
        for bad in (-1, 0o10000, 1 << 80):
            with self.subTest(mode=bad):
                with self.assertRaises(DigestIndexError):
                    FileEntry("a", H_A, bad)


class TestDigestIndexValidation(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        self.assertEqual(len(DigestIndex()), 0)
        self.assertEqual(DigestIndex().entries, ())

    def test_entries_sorted_by_path(self) -> None:
        index = DigestIndex((fe("b"), fe("a"), fe("a/z")))
        self.assertEqual([e.path for e in index.entries], ["a", "a/z", "b"])

    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([fe("a")])  # type: ignore[arg-type]

    def test_entries_must_hold_file_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a", H_A, 0o644),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex((None,))  # type: ignore[arg-type]

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((fe("a"), fe("a", H_B)))

    def test_get(self) -> None:
        index = DigestIndex((fe("a"), fe("b", H_B)))
        self.assertEqual(index.get("b"), fe("b", H_B))
        self.assertIsNone(index.get("missing"))
        with self.assertRaises(DigestIndexError):
            index.get("../a")
        with self.assertRaises(TypeError):
            index.get(None)  # type: ignore[arg-type]


class TestBuildIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_with_digest_and_mode(self) -> None:
        self.put("pkg/a.txt", b"alpha\n", 0o644)
        self.put("run.sh", b"beta\n", 0o755)
        index = build_index(self.root)
        self.assertEqual(index.entries, (fe("pkg/a.txt", H_A, 0o644), fe("run.sh", H_B, 0o755)))

    def test_accepts_str_root(self) -> None:
        self.put("a", b"alpha\n")
        self.assertEqual(build_index(str(self.root)), DigestIndex((fe("a"),)))

    def test_empty_file_digest(self) -> None:
        self.put("empty", b"")
        self.assertEqual(build_index(self.root).entries[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_is_streamed_correctly(self) -> None:
        data = b"x" * ((1 << 16) * 2 + 7)
        self.put("big.bin", data)
        self.assertEqual(build_index(self.root).entries[0].sha256, hashlib.sha256(data).hexdigest())

    def test_deterministic_across_runs(self) -> None:
        for name in ("z", "m/n", "a/b/c"):
            self.put(name)
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_ignore_glob_on_file(self) -> None:
        self.put("keep.txt")
        self.put("skip.pyc")
        self.put("pkg/skip.pyc")
        index = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_ignore_glob_on_relative_path(self) -> None:
        self.put("docs/readme.md")
        self.put("docs/deep/x.md")
        self.put("src/readme.md")
        index = build_index(self.root, ignore=["docs/*"])
        self.assertEqual([e.path for e in index.entries], ["src/readme.md"])

    def test_ignore_glob_prunes_directory(self) -> None:
        self.put("build/out.bin")
        self.put("build/nested/out.bin")
        self.put("src/a.py")
        index = build_index(self.root, ignore=["build"])
        self.assertEqual([e.path for e in index.entries], ["src/a.py"])

    def test_multiple_ignore_globs(self) -> None:
        self.put("a.log")
        self.put("b.tmp")
        self.put("c.txt")
        index = build_index(self.root, ignore=("*.log", "*.tmp"))
        self.assertEqual([e.path for e in index.entries], ["c.txt"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.put("A.LOG")
        self.assertEqual(len(build_index(self.root, ignore=["*.log"])), 1)

    def test_symlinks_are_skipped(self) -> None:
        self.put("real.txt")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real.txt"])

    def test_root_must_exist_and_be_directory(self) -> None:
        self.put("f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_root_wrong_type(self) -> None:
        for bad in (None, 3, ["."]):
            with self.subTest(root=bad):
                with self.assertRaises(TypeError):
                    build_index(bad)  # type: ignore[arg-type]

    def test_ignore_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.log")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_unreadable_file_raises(self) -> None:
        path = self.put("secret.txt")
        os.chmod(path, 0)
        if os.access(path, os.R_OK):
            self.skipTest("running with privileges that ignore file mode")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        index = DigestIndex((fe("a"), fe("b", H_B)))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff())

    def test_empty_indexes_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((fe("a"),))
        new = DigestIndex((fe("b", H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.removed, (fe("a"),))
        self.assertEqual(diff.added, (fe("b", H_B),))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_content_change(self) -> None:
        diff = diff_indexes(DigestIndex((fe("a"),)), DigestIndex((fe("a", H_B),)))
        self.assertEqual(
            diff.modified,
            (PathChange("a", fe("a"), fe("a", H_B), content_changed=True, mode_changed=False),),
        )

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(DigestIndex((fe("a"),)), DigestIndex((fe("a", mode=0o755),)))
        self.assertEqual(
            diff.modified,
            (PathChange("a", fe("a"), fe("a", mode=0o755), content_changed=False, mode_changed=True),),
        )

    def test_content_and_mode_change(self) -> None:
        diff = diff_indexes(DigestIndex((fe("a"),)), DigestIndex((fe("a", H_B, 0o600),)))
        change = diff.modified[0]
        self.assertTrue(change.content_changed and change.mode_changed)

    def test_rename_detected(self) -> None:
        diff = diff_indexes(DigestIndex((fe("old.txt"),)), DigestIndex((fe("new.txt"),)))
        self.assertEqual(
            diff.renamed,
            (RenamePair("old.txt", "new.txt", H_A, 0o644, 0o644),),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_mode_change_is_still_rename(self) -> None:
        diff = diff_indexes(DigestIndex((fe("a", mode=0o644),)), DigestIndex((fe("b", mode=0o755),)))
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A, 0o644, 0o755),))

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes(
            DigestIndex((fe("old.txt"),)), DigestIndex((fe("new.txt"),)), detect_renames=False
        )
        self.assertEqual(diff.renamed, ())
        self.assertEqual([e.path for e in diff.removed], ["old.txt"])
        self.assertEqual([e.path for e in diff.added], ["new.txt"])

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((fe("x1"), fe("x2")))
        new = DigestIndex((fe("y2"), fe("y1")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in diff.renamed],
            [("x1", "y1"), ("x2", "y2")],
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_unpaired_duplicate_remains_removed(self) -> None:
        old = DigestIndex((fe("x1"), fe("x2")))
        new = DigestIndex((fe("y1"),))
        diff = diff_indexes(old, new)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("x1", "y1")])
        self.assertEqual([e.path for e in diff.removed], ["x2"])

    def test_different_content_is_not_rename(self) -> None:
        diff = diff_indexes(DigestIndex((fe("a", H_A),)), DigestIndex((fe("b", H_B),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)

    def test_outputs_sorted_by_path(self) -> None:
        old = DigestIndex((fe("m", H_A), fe("c", H_B), fe("z", H_C)))
        new = DigestIndex((fe("q", H_Z), fe("b", H_A), fe("m", H_B), fe("c", H_B)))
        diff = diff_indexes(old, new)
        self.assertEqual([e.path for e in diff.added], ["b", "q"])
        self.assertEqual([c.path for c in diff.modified], ["m"])
        self.assertEqual([e.path for e in diff.removed], ["z"])
        self.assertEqual(diff.renamed, ())

    def test_is_deterministic(self) -> None:
        old = DigestIndex((fe("a"), fe("b", H_B)))
        new = DigestIndex((fe("c"), fe("b", H_C)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_wrong_argument_types(self) -> None:
        index = DigestIndex((fe("a"),))
        with self.assertRaises(TypeError):
            diff_indexes([fe("a")], index)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, index, detect_renames=1)  # type: ignore[arg-type]


class TestFindModeViolations(unittest.TestCase):
    def test_no_violations(self) -> None:
        index = DigestIndex((fe("a", mode=0o644), fe("b", mode=0o600)))
        self.assertEqual(find_mode_violations(index, {0o644, 0o600}), ())

    def test_reports_disallowed_sorted(self) -> None:
        index = DigestIndex((fe("z", mode=0o777), fe("a", mode=0o755), fe("m", mode=0o644)))
        self.assertEqual(
            find_mode_violations(index, [0o644]),
            (fe("a", mode=0o755), fe("z", mode=0o777)),
        )

    def test_empty_index(self) -> None:
        self.assertEqual(find_mode_violations(DigestIndex(), [0o644]), ())

    def test_allowed_modes_empty_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            find_mode_violations(DigestIndex((fe("a"),)), [])

    def test_allowed_modes_wrong_types(self) -> None:
        index = DigestIndex((fe("a"),))
        with self.assertRaises(TypeError):
            find_mode_violations(index, "644")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_mode_violations(index, 0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_mode_violations(index, [True])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            find_mode_violations(index, [[0o644]])  # type: ignore[list-item]

    def test_allowed_modes_out_of_range(self) -> None:
        with self.assertRaises(DigestIndexError):
            find_mode_violations(DigestIndex((fe("a"),)), [0o10000])
        with self.assertRaises(DigestIndexError):
            find_mode_violations(DigestIndex((fe("a"),)), [-1])

    def test_index_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations([fe("a")], [0o644])  # type: ignore[arg-type]


class TestEndToEnd(TempTreeCase):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        self.put("a/tool.sh", b"beta\n", 0o755)
        self.put("notes.txt", b"alpha\n", 0o644)
        before = build_index(self.root, ignore=["*.log"])
        (self.root / "a/tool.sh").rename(self.root / "a/run.sh")
        os.chmod(self.root / "notes.txt", 0o600)
        self.put("debug.log", b"x")
        after = build_index(self.root, ignore=["*.log"])
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("a/tool.sh", "a/run.sh", H_B, 0o755, 0o755),))
        self.assertEqual([c.path for c in diff.modified], ["notes.txt"])
        self.assertTrue(diff.modified[0].mode_changed)
        self.assertFalse(diff.modified[0].content_changed)
        self.assertEqual(
            find_mode_violations(after, [0o644]),
            (fe("a/run.sh", H_B, 0o755), fe("notes.txt", H_A, 0o600)),
        )


if __name__ == "__main__":
    unittest.main()
