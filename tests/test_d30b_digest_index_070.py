import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_070 import (
    DigestDiff,
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    RenamePair,
    build_digest_index,
    diff_digest_indexes,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def entry(path: str, sha: str = H_A, size: int = 6, mode: int = 0o644) -> DigestEntry:
    return DigestEntry(path=path, sha256=sha, size=size, mode=mode)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestEntryValidation(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = entry("a/b.txt", size=0, mode=0o7777)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a/b.txt", H_A, 0, 0o7777))

    def test_entries_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").path = "b"  # type: ignore[misc]

    def test_path_must_be_string(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestEntry(path=bad, sha256=H_A, size=0, mode=0)  # type: ignore[arg-type]

    def test_path_must_be_normalised_relative(self) -> None:
        for bad in ("", "/abs", "a/../b", "./a", "a//b", "a/", "a\\b", "a\x00b", "..", "."):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                entry(bad)

    def test_sha256_must_be_lowercase_hex_of_length_64(self) -> None:
        for bad in ("", H_A.upper(), H_A[:-1], H_A + "0", "g" * 64, H_A + "\n", 0):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestEntry(path="a", sha256=bad, size=0, mode=0)  # type: ignore[arg-type]

    def test_size_rejects_negative_bool_and_non_int_values(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(bad=repr(bad)), self.assertRaises(DigestIndexError):
                entry("a", size=bad)  # type: ignore[arg-type]

    def test_size_accepts_arbitrarily_large_int(self) -> None:
        self.assertEqual(entry("a", size=10**30).size, 10**30)

    def test_mode_range_is_enforced(self) -> None:
        for bad in (-1, 0o10000, False, 420.0, "644"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                entry("a", mode=bad)  # type: ignore[arg-type]


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex(())
        self.assertEqual(len(index), 0)
        self.assertEqual(index.by_path(), {})

    def test_list_input_is_sorted_into_tuple(self) -> None:
        index = DigestIndex([entry("b"), entry("a")])  # type: ignore[arg-type]
        self.assertIsInstance(index.entries, tuple)
        self.assertEqual([e.path for e in index.entries], ["a", "b"])

    def test_sorting_is_by_code_point(self) -> None:
        index = DigestIndex((entry("b"), entry("B"), entry("a/z"), entry("a.txt")))
        self.assertEqual([e.path for e in index.entries], ["B", "a.txt", "a/z", "b"])

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", sha=H_B)))

    def test_entries_must_be_tuple_or_list(self) -> None:
        for bad in (None, entry("a"), "a", {"a": entry("a")}, {entry("a")}):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_entries_must_be_digest_entries(self) -> None:
        for bad in (("a",), (None,), ({"path": "a"},), (["a", H_A, 0, 0],)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_by_path_returns_fresh_mapping(self) -> None:
        index = DigestIndex((entry("a"),))
        mapping = index.by_path()
        mapping.clear()
        self.assertEqual(len(index.by_path()), 1)


class TestBuild(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_digest_index(self.root), DigestIndex(()))

    def test_indexes_regular_files_with_digest_size_and_mode(self) -> None:
        self.put("pkg/a.txt", b"alpha\n", mode=0o600)
        self.put("b.txt", b"beta\n", mode=0o755)
        index = build_digest_index(str(self.root))
        self.assertEqual(
            index.entries,
            (
                DigestEntry("b.txt", H_B, 5, 0o755),
                DigestEntry("pkg/a.txt", H_A, 6, 0o600),
            ),
        )

    def test_empty_file_has_known_digest(self) -> None:
        self.put("empty", b"")
        (e,) = build_digest_index(self.root).entries
        self.assertEqual((e.size, e.sha256), (0, hashlib.sha256(b"").hexdigest()))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.put("big", data)
        (e,) = build_digest_index(self.root).entries
        self.assertEqual(e.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(e.size, len(data))

    def test_accepts_os_pathlike(self) -> None:
        self.put("a")
        self.assertEqual(len(build_digest_index(self.root)), 1)

    def test_rebuild_is_deterministic(self) -> None:
        for name in ("z", "m/n", "a"):
            self.put(name)
        self.assertEqual(build_digest_index(self.root), build_digest_index(self.root))

    def test_ignore_glob_matches_file_path(self) -> None:
        self.put("keep.txt")
        self.put("drop.pyc")
        self.put("sub/drop.pyc")
        index = build_digest_index(self.root, ignore=["*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_ignore_glob_on_relative_path(self) -> None:
        self.put("build/out.bin")
        self.put("src/build.txt")
        index = build_digest_index(self.root, ignore=["build/*"])
        self.assertEqual([e.path for e in index.entries], ["src/build.txt"])

    def test_ignored_directory_is_pruned(self) -> None:
        self.put("node_modules/x/y.js")
        self.put("node_modules/z.js")
        self.put("main.js")
        index = build_digest_index(self.root, ignore=("node_modules",))
        self.assertEqual([e.path for e in index.entries], ["main.js"])

    def test_no_ignore_globs_keeps_everything(self) -> None:
        self.put("a.pyc")
        self.assertEqual(len(build_digest_index(self.root, ignore=())), 1)

    def test_ignore_matching_nothing_keeps_everything(self) -> None:
        self.put("a")
        self.put("b")
        self.assertEqual(len(build_digest_index(self.root, ignore=["nomatch*"])), 2)

    def test_symlinks_are_not_indexed(self) -> None:
        target = self.put("real.txt")
        try:
            os.symlink(target, self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported on this platform")
        self.assertEqual([e.path for e in build_digest_index(self.root).entries], ["real.txt"])

    def test_symlinked_directory_is_not_followed(self) -> None:
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in outside.iterdir()] and outside.rmdir())
        (outside / "secret.txt").write_bytes(b"x")
        try:
            os.symlink(outside, self.root / "linkdir", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported on this platform")
        self.assertEqual(build_digest_index(self.root), DigestIndex(()))

    def test_non_regular_files_are_skipped(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        self.put("plain")
        self.assertEqual([e.path for e in build_digest_index(self.root).entries], ["plain"])

    def test_root_must_exist_and_be_directory(self) -> None:
        self.put("file.txt")
        for bad in (self.root / "missing", self.root / "file.txt"):
            with self.subTest(bad=str(bad)), self.assertRaises(DigestIndexError):
                build_digest_index(bad)

    def test_root_type_is_checked(self) -> None:
        for bad in (None, 1, b"/tmp", bytearray(b"/tmp"), ["/tmp"]):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(DigestIndexError):
                build_digest_index(bad)

    def test_ignore_must_be_iterable_of_strings(self) -> None:
        for bad in ("*.pyc", b"*.pyc", None, 5, ["*.pyc", None], [""], ["a\x00"], [b"x"]):
            with self.subTest(bad=repr(bad)), self.assertRaises(DigestIndexError):
                build_digest_index(self.root, ignore=bad)

    def test_unreadable_file_raises_without_content(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root can read unreadable files")
        path = self.put("secret.txt", b"classified")
        os.chmod(path, 0)
        self.addCleanup(os.chmod, path, 0o600)
        with self.assertRaises(DigestIndexError) as ctx:
            build_digest_index(self.root)
        self.assertNotIn("classified", str(ctx.exception))


class TestDiff(unittest.TestCase):
    def idx(self, *entries: DigestEntry) -> DigestIndex:
        return DigestIndex(entries)

    def test_identical_indexes(self) -> None:
        a = self.idx(entry("a"), entry("b", sha=H_B))
        diff = diff_digest_indexes(a, a)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, DigestDiff((), (), (), (), ()))

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_digest_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_and_removed(self) -> None:
        old = self.idx(entry("gone", sha=H_B))
        new = self.idx(entry("fresh", sha=H_C))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_changed_content(self) -> None:
        diff = diff_digest_indexes(self.idx(entry("a")), self.idx(entry("a", sha=H_B)))
        self.assertEqual(diff.changed, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_size_change_alone_is_not_reported(self) -> None:
        diff = diff_digest_indexes(self.idx(entry("a", size=1)), self.idx(entry("a", size=2)))
        self.assertTrue(diff.identical)

    def test_mode_ignored_without_check_mode(self) -> None:
        diff = diff_digest_indexes(self.idx(entry("a", mode=0o644)), self.idx(entry("a", mode=0o755)))
        self.assertTrue(diff.identical)

    def test_mode_changed_with_check_mode(self) -> None:
        diff = diff_digest_indexes(
            self.idx(entry("a", mode=0o644), entry("b")),
            self.idx(entry("a", mode=0o755), entry("b", mode=0o644)),
            check_mode=True,
        )
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.changed, ())

    def test_mode_and_content_change_reports_changed_only_for_content(self) -> None:
        diff = diff_digest_indexes(
            self.idx(entry("a", mode=0o644)),
            self.idx(entry("a", sha=H_B, mode=0o755)),
            check_mode=True,
        )
        self.assertEqual(diff.changed, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_is_paired_by_digest(self) -> None:
        old = self.idx(entry("old/name.txt", sha=H_B))
        new = self.idx(entry("new/name.txt", sha=H_B))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", H_B),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_pairs_are_one_to_one_in_path_order(self) -> None:
        old = self.idx(entry("x", sha=H_A), entry("y", sha=H_A))
        new = self.idx(entry("p", sha=H_A), entry("q", sha=H_A), entry("r", sha=H_A))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("x", "p", H_A), RenamePair("y", "q", H_A)),
        )
        self.assertEqual(diff.added, ("r",))
        self.assertEqual(diff.removed, ())

    def test_unpaired_digests_are_not_renames(self) -> None:
        diff = diff_digest_indexes(self.idx(entry("a", sha=H_A)), self.idx(entry("b", sha=H_B)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual((diff.removed, diff.added), (("a",), ("b",)))

    def test_rename_with_mode_check_still_reports_only_rename(self) -> None:
        diff = diff_digest_indexes(
            self.idx(entry("a", mode=0o644)),
            self.idx(entry("b", mode=0o600)),
            check_mode=True,
        )
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A),))
        self.assertEqual(diff.mode_changed, ())

    def test_outputs_are_sorted_and_deterministic(self) -> None:
        old = self.idx(entry("m"), entry("c"), entry("z", sha=H_B))
        new = self.idx(entry("n"), entry("d"), entry("y", sha=H_C))
        first = diff_digest_indexes(old, new, check_mode=True)
        self.assertEqual(first, diff_digest_indexes(old, new, check_mode=True))
        self.assertEqual(first.added, ("y",))
        self.assertEqual(first.removed, ("z",))
        self.assertEqual(first.renamed, (RenamePair("c", "d", H_A), RenamePair("m", "n", H_A)))

    def test_diff_result_is_frozen(self) -> None:
        diff = diff_digest_indexes(DigestIndex(()), DigestIndex(()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]

    def test_inputs_must_be_digest_indexes(self) -> None:
        good = DigestIndex(())
        for bad in (None, [], (), {}, "x", good.entries):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(DigestIndexError):
                diff_digest_indexes(bad, good)
            with self.subTest(bad=type(bad).__name__), self.assertRaises(DigestIndexError):
                diff_digest_indexes(good, bad)

    def test_check_mode_must_be_bool(self) -> None:
        good = DigestIndex(())
        for bad in (None, 0, 1, "yes", []):
            with self.subTest(bad=repr(bad)), self.assertRaises(DigestIndexError):
                diff_digest_indexes(good, good, check_mode=bad)


class TestBuildAndDiffTogether(TempTree):
    def test_rename_detected_across_real_trees(self) -> None:
        self.put("old.txt", b"same bytes\n", mode=0o644)
        before = build_digest_index(self.root)
        (self.root / "moved").mkdir()
        (self.root / "old.txt").rename(self.root / "moved" / "new.txt")
        after = build_digest_index(self.root)
        diff = diff_digest_indexes(before, after, check_mode=True)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("old.txt", "moved/new.txt")])
        self.assertFalse(diff.identical)

    def test_identical_trees_produce_identical_diff(self) -> None:
        self.put("a")
        self.put("d/b")
        self.assertTrue(
            diff_digest_indexes(build_digest_index(self.root), build_digest_index(self.root)).identical
        )

    def test_mode_change_detected_on_disk(self) -> None:
        path = self.put("run.sh", b"echo\n", mode=0o644)
        before = build_digest_index(self.root)
        os.chmod(path, 0o755)
        after = build_digest_index(self.root)
        self.assertEqual(diff_digest_indexes(before, after).mode_changed, ())
        self.assertEqual(diff_digest_indexes(before, after, check_mode=True).mode_changed, ("run.sh",))
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o755)


if __name__ == "__main__":
    unittest.main()
