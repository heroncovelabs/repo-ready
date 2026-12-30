import dataclasses
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_080 import (
    DEFAULT_MODE,
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
    index_directory,
    matches_ignore,
)

A = b"alpha\n"
B = b"beta\n"
H_A = hashlib.sha256(A).hexdigest()
H_B = hashlib.sha256(B).hexdigest()
H_EMPTY = hashlib.sha256(b"").hexdigest()


def fd(path="a.txt", sha=H_A, size=len(A), mode=DEFAULT_MODE):
    return FileDigest(path, sha, size, mode)


class TestFileDigest(unittest.TestCase):
    def test_fields_and_executable_flag(self):
        entry = fd(mode=0o755)
        self.assertEqual(entry.path, "a.txt")
        self.assertTrue(entry.executable)
        self.assertFalse(fd().executable)

    def test_to_dict(self):
        self.assertEqual(fd().to_dict(), {"path": "a.txt", "sha256": H_A, "size": len(A), "mode": 0o644})

    def test_rejects_non_canonical_path(self):
        for bad in ["", "/abs", "dir/", "a//b", "./a", "a/../b", "a\\b", "a\x00b"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                fd(path=bad)

    def test_rejects_wrong_path_type(self):
        with self.assertRaises(TypeError):
            fd(path=b"a.txt")
        with self.assertRaises(TypeError):
            fd(path=["a.txt"])

    def test_rejects_bad_sha256(self):
        for bad in [H_A.upper(), H_A[:-1], "g" * 64, "", "a" * 65]:
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                fd(sha=bad)

    def test_rejects_non_str_sha256_without_comparing(self):
        with self.assertRaises(TypeError):
            fd(sha=["x"])
        with self.assertRaises(TypeError):
            fd(sha=None)

    def test_size_validation(self):
        with self.assertRaises(DigestIndexError):
            fd(size=-1)
        with self.assertRaises(TypeError):
            fd(size=True)
        with self.assertRaises(TypeError):
            fd(size=1.0)
        self.assertEqual(fd(size=10**30).size, 10**30)  # big ints must not overflow

    def test_mode_validation(self):
        with self.assertRaises(DigestIndexError):
            fd(mode=0o10000)
        with self.assertRaises(DigestIndexError):
            fd(mode=-1)
        with self.assertRaises(TypeError):
            fd(mode=True)
        with self.assertRaises(DigestIndexError):
            fd(mode=10**30)
        with self.assertRaises(TypeError):
            fd(mode=644.0)

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            fd().path = "b.txt"


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self):
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.paths(), ())
        self.assertEqual(index.to_dict(), {"version": 1, "files": []})

    def test_entries_must_be_tuple(self):
        with self.assertRaises(TypeError):
            DigestIndex([fd()])

    def test_entries_must_be_file_digests(self):
        with self.assertRaises(TypeError):
            DigestIndex((("a.txt", H_A, 1, 0o644),))

    def test_entries_must_be_sorted(self):
        with self.assertRaises(DigestIndexError):
            DigestIndex((fd("b.txt"), fd("a.txt")))

    def test_entries_must_be_unique(self):
        with self.assertRaises(DigestIndexError):
            DigestIndex((fd("a.txt"), fd("a.txt")))

    def test_get_and_contains(self):
        index = DigestIndex((fd("a.txt"), fd("b/c.txt", H_B, len(B))))
        self.assertEqual(index.get("b/c.txt").sha256, H_B)
        self.assertIsNone(index.get("missing"))
        self.assertIn("a.txt", index)
        self.assertNotIn("zzz", index)
        with self.assertRaises(DigestIndexError):
            index.get("../escape")
        with self.assertRaises(TypeError):
            index.get(None)

    def test_iteration_order_is_sorted(self):
        index = build_index({"z": A, "a": B, "m/n": A})
        self.assertEqual([e.path for e in index], ["a", "m/n", "z"])


class TestMatchesIgnore(unittest.TestCase):
    def test_no_patterns_matches_nothing(self):
        self.assertFalse(matches_ignore("a.txt", ()))

    def test_basename_pattern_matches_nested_file(self):
        self.assertTrue(matches_ignore("logs/app.log", ["*.log"]))
        self.assertFalse(matches_ignore("logs/app.txt", ["*.log"]))

    def test_slash_pattern_matches_full_path(self):
        self.assertTrue(matches_ignore("build/out.bin", ["build/*"]))
        self.assertFalse(matches_ignore("src/build/out.bin", ["build/*"]))

    def test_double_star_prefix_matches_root_and_nested(self):
        self.assertTrue(matches_ignore("a.pyc", ["**/*.pyc"]))
        self.assertTrue(matches_ignore("x/y/a.pyc", ["**/*.pyc"]))

    def test_matching_is_case_sensitive(self):
        self.assertFalse(matches_ignore("README.MD", ["*.md"]))

    def test_invalid_arguments(self):
        with self.assertRaises(DigestIndexError):
            matches_ignore("../x", ["*"])
        with self.assertRaises(TypeError):
            matches_ignore("x", "*.log")
        with self.assertRaises(TypeError):
            matches_ignore("x", [1])
        with self.assertRaises(DigestIndexError):
            matches_ignore("x", [""])
        with self.assertRaises(DigestIndexError):
            matches_ignore("x", ["   "])
        with self.assertRaises(DigestIndexError):
            matches_ignore("x", ["a\x00"])


class TestBuildIndex(unittest.TestCase):
    def test_empty_contents(self):
        index = build_index({})
        self.assertEqual(len(index), 0)

    def test_happy_path_hashes_and_sizes(self):
        index = build_index({"b.txt": B, "a.txt": A})
        self.assertEqual(index.paths(), ("a.txt", "b.txt"))
        self.assertEqual(index.get("a.txt"), FileDigest("a.txt", H_A, len(A), DEFAULT_MODE))
        self.assertEqual(index.get("b.txt").sha256, H_B)

    def test_empty_file_and_bytearray(self):
        index = build_index({"empty": b"", "buf": bytearray(A)})
        self.assertEqual(index.get("empty").sha256, H_EMPTY)
        self.assertEqual(index.get("empty").size, 0)
        self.assertEqual(index.get("buf").sha256, H_A)

    def test_modes_applied(self):
        index = build_index({"run.sh": A, "a.txt": A}, modes={"run.sh": 0o755})
        self.assertEqual(index.get("run.sh").mode, 0o755)
        self.assertEqual(index.get("a.txt").mode, DEFAULT_MODE)

    def test_ignore_removes_matching_paths(self):
        index = build_index({"a.txt": A, "cache/x.pyc": B, "b.pyc": B}, ignore=["*.pyc"])
        self.assertEqual(index.paths(), ("a.txt",))

    def test_ignored_path_with_mode_is_an_error(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a.pyc": A}, modes={"a.pyc": 0o755}, ignore=["*.pyc"])

    def test_deterministic_regardless_of_insertion_order(self):
        one = build_index({"a": A, "b": B, "c/d": A})
        two = build_index({"c/d": A, "b": B, "a": A})
        self.assertEqual(one.to_json(), two.to_json())
        self.assertEqual(one.fingerprint(), two.fingerprint())

    def test_rejects_non_mapping_contents(self):
        with self.assertRaises(TypeError):
            build_index([("a", A)])
        with self.assertRaises(TypeError):
            build_index(None)

    def test_rejects_str_content(self):
        with self.assertRaises(TypeError):
            build_index({"a.txt": "alpha"})

    def test_rejects_non_bytes_content_types(self):
        for bad in [None, 3, ["x"], {"k": 1}]:
            with self.subTest(value=bad), self.assertRaises(TypeError):
                build_index({"a.txt": bad})

    def test_rejects_bad_paths(self):
        for bad in ["", "/a", "a/", "a/../b", "a\\b", "./a"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                build_index({bad: A})

    def test_rejects_non_str_path(self):
        with self.assertRaises(TypeError):
            build_index({1: A})
        with self.assertRaises(TypeError):
            build_index({("a",): A})

    def test_modes_must_be_mapping_or_none(self):
        with self.assertRaises(TypeError):
            build_index({"a": A}, modes=[("a", 0o755)])

    def test_modes_must_name_known_paths(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a": A}, modes={"missing": 0o755})

    def test_mode_values_validated(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a": A}, modes={"a": 0o7777 + 1})
        with self.assertRaises(TypeError):
            build_index({"a": A}, modes={"a": "755"})
        with self.assertRaises(TypeError):
            build_index({"a": A}, modes={"a": False})

    def test_ignore_must_be_iterable_of_str(self):
        with self.assertRaises(TypeError):
            build_index({"a": A}, ignore="*.txt")
        with self.assertRaises(TypeError):
            build_index({"a": A}, ignore=[None])
        with self.assertRaises(DigestIndexError):
            build_index({"a": A}, ignore=[""])

    def test_ignore_none_is_rejected_not_defaulted(self):
        with self.assertRaises(TypeError):
            build_index({"a": A}, ignore=None)


class TestCanonicalForm(unittest.TestCase):
    def test_json_is_canonical(self):
        index = build_index({"b": B, "a": A}, modes={"a": 0o755})
        text = index.to_json()
        self.assertTrue(text.endswith("\n"))
        self.assertNotIn(" ", text)
        data = json.loads(text)
        self.assertEqual(data["version"], 1)
        self.assertEqual([f["path"] for f in data["files"]], ["a", "b"])
        self.assertEqual(data["files"][0]["mode"], 0o755)

    def test_round_trip(self):
        index = build_index({"a": A, "d/b": B}, modes={"d/b": 0o600})
        again = DigestIndex.from_dict(json.loads(index.to_json()))
        self.assertEqual(again, index)
        self.assertEqual(again.fingerprint(), index.fingerprint())

    def test_fingerprint_changes_with_content(self):
        self.assertNotEqual(build_index({"a": A}).fingerprint(), build_index({"a": B}).fingerprint())

    def test_from_dict_strict(self):
        good = build_index({"a": A}).to_dict()
        with self.assertRaises(TypeError):
            DigestIndex.from_dict([good])
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_dict({"version": 1, "files": [], "extra": 1})
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_dict({"version": 2, "files": []})
        with self.assertRaises(TypeError):
            DigestIndex.from_dict({"version": True, "files": []})
        with self.assertRaises(TypeError):
            DigestIndex.from_dict({"version": 1, "files": "x"})
        with self.assertRaises(TypeError):
            DigestIndex.from_dict({"version": 1, "files": ["x"]})
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_dict({"version": 1, "files": [{"path": "a"}]})


class TestIndexDirectory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_empty_directory(self):
        self.assertEqual(len(index_directory(self.root)), 0)

    def test_indexes_nested_files_with_posix_paths(self):
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.txt").write_bytes(B)
        (self.root / "a.txt").write_bytes(A)
        index = index_directory(self.root)
        self.assertEqual(index.paths(), ("a.txt", "sub/b.txt"))
        self.assertEqual(index.get("sub/b.txt").sha256, H_B)

    def test_ignore_globs_applied(self):
        (self.root / "keep.txt").write_bytes(A)
        (self.root / "debug.log").write_bytes(B)
        (self.root / "nested").mkdir()
        (self.root / "nested" / "x.log").write_bytes(B)
        index = index_directory(self.root, ignore=["*.log"])
        self.assertEqual(index.paths(), ("keep.txt",))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self):
        (self.root / "real.txt").write_bytes(A)
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlinks here")
        self.assertEqual(index_directory(self.root).paths(), ("real.txt",))

    @unittest.skipUnless(os.name == "posix", "mode bits are POSIX-only")
    def test_mode_bits_recorded(self):
        path = self.root / "run.sh"
        path.write_bytes(A)
        os.chmod(path, 0o755)
        self.assertEqual(index_directory(self.root).get("run.sh").mode, 0o755)

    def test_rejects_missing_or_file_root(self):
        with self.assertRaises(DigestIndexError):
            index_directory(self.root / "missing")
        file_path = self.root / "f"
        file_path.write_bytes(A)
        with self.assertRaises(DigestIndexError):
            index_directory(file_path)

    def test_rejects_bad_root_types(self):
        with self.assertRaises(TypeError):
            index_directory(None)
        with self.assertRaises(TypeError):
            index_directory(3)
        with self.assertRaises(DigestIndexError):
            index_directory("")
        with self.assertRaises(DigestIndexError):
            index_directory("a\x00b")

    def test_accepts_path_like_root(self):
        (self.root / "a.txt").write_bytes(A)
        self.assertEqual(index_directory(self.root).paths(), ("a.txt",))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self):
        index = build_index({"a": A, "b": B})
        diff = diff_indexes(index, index)
        self.assertIsInstance(diff, IndexDiff)
        self.assertTrue(diff.is_clean)

    def test_empty_indexes_are_clean(self):
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self):
        old = build_index({"a": A})
        new = build_index({"b": B})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))
        self.assertFalse(diff.is_clean)

    def test_modified_content(self):
        diff = diff_indexes(build_index({"a": A}), build_index({"a": B}))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mode_change_only(self):
        diff = diff_indexes(build_index({"a": A}), build_index({"a": A}, modes={"a": 0o755}))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_clean)

    def test_mode_and_content_change_both_reported(self):
        diff = diff_indexes(build_index({"a": A}), build_index({"a": B}, modes={"a": 0o600}))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_detected_by_identical_content(self):
        diff = diff_indexes(build_index({"old.txt": A}), build_index({"new.txt": A}))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled(self):
        diff = diff_indexes(build_index({"old.txt": A}), build_index({"new.txt": A}), detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_rename_pairs_are_deterministic_when_duplicates(self):
        old = build_index({"x1": A, "x2": A})
        new = build_index({"y1": A, "y2": A, "y3": A})
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("x1", "y1", H_A), RenamePair("x2", "y2", H_A)),
        )
        self.assertEqual(diff.added, ("y3",))
        self.assertEqual(diff.removed, ())

    def test_rename_requires_same_hash(self):
        diff = diff_indexes(build_index({"a": A}), build_index({"b": B}))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rename_not_paired_with_existing_path(self):
        # "a" is modified, not removed, so its old content must not pair with "c".
        old = build_index({"a": A, "b": B})
        new = build_index({"a": B, "c": A})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ("b",))

    def test_results_are_sorted(self):
        diff = diff_indexes(build_index({"z": A, "m": B}), build_index({"c": B, "q": A}))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.renamed, (RenamePair("m", "c", H_B), RenamePair("z", "q", H_A)))

    def test_rejects_non_index_arguments(self):
        with self.assertRaises(TypeError):
            diff_indexes(None, DigestIndex())
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), {"a": 1})

    def test_rejects_non_bool_detect_renames(self):
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=None)


if __name__ == "__main__":
    unittest.main()
