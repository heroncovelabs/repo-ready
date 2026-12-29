import hashlib
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d29a_digest_index_180 import (
    DEFAULT_MODE,
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeViolation,
    ModifiedEntry,
    RenamePair,
    build_index,
    check_modes,
    diff_indexes,
    index_directory,
    render_index,
)

SHA_A = hashlib.sha256(b"alpha").hexdigest()
SHA_B = hashlib.sha256(b"beta").hexdigest()
SHA_C = hashlib.sha256(b"gamma").hexdigest()


def entry(path: str, content: bytes = b"x", mode: int = DEFAULT_MODE) -> DigestEntry:
    return DigestEntry(path, hashlib.sha256(content).hexdigest(), len(content), mode)


def index_of(*entries: DigestEntry) -> DigestIndex:
    return DigestIndex(tuple(sorted(entries, key=lambda e: e.path)))


class TestFileRecord(unittest.TestCase):
    def test_defaults_to_regular_file_mode(self) -> None:
        self.assertEqual(FileRecord("a.txt", b"").mode, 0o644)

    def test_accepts_bytearray_content_and_normalises_to_bytes(self) -> None:
        index = build_index([FileRecord("a.txt", bytearray(b"abc"))])
        self.assertEqual(index.entries[0].sha256, hashlib.sha256(b"abc").hexdigest())

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a.txt", b"")  # type: ignore[arg-type]

    def test_rejects_str_content(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a.txt", "text")  # type: ignore[arg-type]

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a.txt", b"", True)  # type: ignore[arg-type]

    def test_rejects_huge_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a.txt", b"", 10**400)

    def test_rejects_mode_above_0o777(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a.txt", b"", 0o1000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a.txt", b"", -1)


class TestPathValidation(unittest.TestCase):
    def bad_paths(self) -> list[str]:
        return [
            "",
            "/abs/path",
            "a//b",
            "a/",
            "./a",
            "a/./b",
            "a/../b",
            "..",
            "a\\b",
            "a\nb",
            "a\x00b",
            "a\x7fb",
        ]

    def test_rejects_malformed_paths(self) -> None:
        for path in self.bad_paths():
            with self.subTest(path=path):
                with self.assertRaises(DigestIndexError):
                    FileRecord(path, b"")

    def test_rejects_non_string_path_types(self) -> None:
        for path in (None, 1, ["a.txt"], ("a.txt",), b"a.txt"):
            with self.subTest(path=path):
                with self.assertRaises(TypeError):
                    FileRecord(path, b"")  # type: ignore[arg-type]

    def test_accepts_unicode_and_dotted_names(self) -> None:
        for path in ("café/naïve.txt", ".hidden", "a/.b/c..d", "dir with space/x"):
            with self.subTest(path=path):
                self.assertEqual(FileRecord(path, b"").path, path)


class TestDigestEntry(unittest.TestCase):
    def test_fields_are_stored(self) -> None:
        e = DigestEntry("a.txt", SHA_A, 5, 0o755)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a.txt", SHA_A, 5, 0o755))

    def test_rejects_uppercase_or_short_digest(self) -> None:
        for digest in (SHA_A.upper(), SHA_A[:-1], "z" * 64, ""):
            with self.subTest(digest=digest):
                with self.assertRaises(DigestIndexError):
                    DigestEntry("a.txt", digest, 1)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a.txt", ["0" * 64], 1)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a.txt", SHA_A, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestEntry("a.txt", SHA_A, True)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestEntry("a.txt", SHA_A, -1)

    def test_rejects_bad_mode(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a.txt", SHA_A, 1, "0644")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestEntry("a.txt", SHA_A, 1, 0o10000)

    def test_is_immutable(self) -> None:
        e = DigestEntry("a.txt", SHA_A, 1)
        with self.assertRaises(FrozenInstanceError):
            e.size = 2  # type: ignore[misc]


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.paths(), ())
        self.assertIsNone(index.get("a.txt"))

    def test_rejects_list_of_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([entry("a.txt")])  # type: ignore[arg-type]

    def test_rejects_non_entry_members(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a.txt", SHA_A, 1, 0o644),))  # type: ignore[arg-type]

    def test_rejects_unsorted_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b.txt"), entry("a.txt")))

    def test_rejects_duplicate_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a.txt"), entry("a.txt", b"other")))

    def test_get_validates_path(self) -> None:
        index = index_of(entry("a.txt"))
        with self.assertRaises(DigestIndexError):
            index.get("../a.txt")
        with self.assertRaises(TypeError):
            index.get(None)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_empty_records_give_empty_index(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())

    def test_empty_content_has_known_digest(self) -> None:
        index = build_index([FileRecord("empty", b"")])
        e = index.entries[0]
        self.assertEqual(e.sha256, hashlib.sha256(b"").hexdigest())
        self.assertEqual(e.size, 0)

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        records = [FileRecord("z.txt", b"1"), FileRecord("a/b.txt", b"2"), FileRecord("a.txt", b"3")]
        forward = build_index(records)
        backward = build_index(list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.paths(), ("a.txt", "a/b.txt", "z.txt"))

    def test_is_deterministic(self) -> None:
        records = [FileRecord("x", b"1"), FileRecord("y", b"2")]
        self.assertEqual(render_index(build_index(records)), render_index(build_index(records)))

    def test_duplicate_paths_are_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([FileRecord("a", b"1"), FileRecord("a", b"2")])

    def test_ignore_drops_matching_records(self) -> None:
        records = [FileRecord("keep.py", b"1"), FileRecord("build.log", b"2")]
        index = build_index(records, ignore=["*.log"])
        self.assertEqual(index.paths(), ("keep.py",))

    def test_ignored_duplicates_do_not_conflict(self) -> None:
        records = [FileRecord("a.log", b"1"), FileRecord("a.log", b"2")]
        self.assertEqual(build_index(records, ignore=["*.log"]), DigestIndex())

    def test_ignore_accepts_any_iterable_of_str(self) -> None:
        records = [FileRecord("a.log", b""), FileRecord("b.tmp", b"")]
        self.assertEqual(build_index(records, ignore=("*.log",)).paths(), ("b.tmp",))
        self.assertEqual(build_index(records, ignore=iter(["*.log", "*.tmp"])).paths(), ())

    def test_rejects_str_as_records(self) -> None:
        with self.assertRaises(TypeError):
            build_index("a.txt")  # type: ignore[arg-type]

    def test_rejects_mapping_as_records(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a.txt": b""})  # type: ignore[arg-type]

    def test_rejects_non_record_members(self) -> None:
        with self.assertRaises(TypeError):
            build_index([("a.txt", b"")])  # type: ignore[list-item]

    def test_rejects_non_iterable_records(self) -> None:
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_rejects_bare_string_ignore(self) -> None:
        with self.assertRaises(TypeError):
            build_index([], ignore="*.log")  # type: ignore[arg-type]

    def test_rejects_non_str_ignore_pattern(self) -> None:
        with self.assertRaises(TypeError):
            build_index([], ignore=[1])  # type: ignore[list-item]

    def test_rejects_invalid_ignore_patterns(self) -> None:
        for pattern in ("", "/abs", "a//b", "../x", "a\nb", "a**b", "a\\b"):
            with self.subTest(pattern=pattern):
                with self.assertRaises(DigestIndexError):
                    build_index([], ignore=[pattern])


class TestGlobSemantics(unittest.TestCase):
    def matched(self, pattern: str, paths: list[str]) -> list[str]:
        records = [FileRecord(p, b"") for p in paths]
        kept = build_index(records, ignore=[pattern]).paths()
        return [p for p in paths if p not in kept]

    def test_star_does_not_cross_directories(self) -> None:
        self.assertEqual(self.matched("*.log", ["a.log", "dir/a.log"]), ["a.log"])

    def test_double_star_matches_any_depth(self) -> None:
        self.assertEqual(
            self.matched("**/*.log", ["a.log", "x/a.log", "x/y/z.log", "x/a.txt"]),
            ["a.log", "x/a.log", "x/y/z.log"],
        )

    def test_directory_prefix_pattern(self) -> None:
        self.assertEqual(
            self.matched("build/**", ["build/a", "build/x/b", "src/build"]),
            ["build/a", "build/x/b"],
        )

    def test_question_mark_and_classes(self) -> None:
        self.assertEqual(self.matched("f?.txt", ["fa.txt", "fab.txt"]), ["fa.txt"])
        self.assertEqual(self.matched("f[ab].txt", ["fa.txt", "fc.txt"]), ["fa.txt"])

    def test_double_star_alone_matches_everything(self) -> None:
        self.assertEqual(self.matched("**", ["a", "b/c"]), ["a", "b/c"])

    def test_match_is_case_sensitive(self) -> None:
        self.assertEqual(self.matched("*.LOG", ["a.log"]), [])


class TestRenderIndex(unittest.TestCase):
    def test_empty_index_renders_empty_string(self) -> None:
        self.assertEqual(render_index(DigestIndex()), "")

    def test_manifest_format(self) -> None:
        index = index_of(entry("a.txt", b"alpha", 0o755), entry("b/c.txt", b"beta"))
        expected = (
            f"{SHA_A}  0755  5  a.txt\n"
            f"{SHA_B}  0644  4  b/c.txt\n"
        )
        self.assertEqual(render_index(index), expected)

    def test_mode_is_four_digit_octal(self) -> None:
        index = index_of(entry("a", b"", 0o600))
        self.assertIn("  0600  ", render_index(index))

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            render_index([])  # type: ignore[arg-type]


class TestCheckModes(unittest.TestCase):
    def setUp(self) -> None:
        self.index = index_of(entry("run.sh", b"#", 0o755), entry("README", b"r", 0o644))

    def test_no_violations_when_modes_match(self) -> None:
        self.assertEqual(check_modes(self.index, {"run.sh": 0o755}), ())

    def test_reports_wrong_mode(self) -> None:
        self.assertEqual(
            check_modes(self.index, {"README": 0o755}),
            (ModeViolation("README", 0o755, 0o644),),
        )

    def test_reports_missing_path_with_none_actual(self) -> None:
        self.assertEqual(
            check_modes(self.index, {"gone.sh": 0o755}),
            (ModeViolation("gone.sh", 0o755, None),),
        )

    def test_violations_sorted_by_path(self) -> None:
        violations = check_modes(self.index, {"zz": 0o600, "README": 0o600, "aa": 0o600})
        self.assertEqual([v.path for v in violations], ["README", "aa", "zz"])

    def test_empty_expectation_is_clean(self) -> None:
        self.assertEqual(check_modes(self.index, {}), ())

    def test_unlisted_paths_are_not_checked(self) -> None:
        self.assertEqual(check_modes(self.index, {"README": 0o644}), ())

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            check_modes({}, {})  # type: ignore[arg-type]

    def test_rejects_non_mapping_expectation(self) -> None:
        with self.assertRaises(TypeError):
            check_modes(self.index, [("run.sh", 0o755)])  # type: ignore[arg-type]

    def test_rejects_bad_expected_mode(self) -> None:
        with self.assertRaises(TypeError):
            check_modes(self.index, {"run.sh": "0755"})  # type: ignore[dict-item]
        with self.assertRaises(DigestIndexError):
            check_modes(self.index, {"run.sh": 10**400})

    def test_rejects_bad_expected_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(self.index, {"/run.sh": 0o755})


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_have_no_changes(self) -> None:
        index = index_of(entry("a"), entry("b"))
        diff = diff_indexes(index, index)
        self.assertEqual(diff, IndexDiff())
        self.assertFalse(diff.has_changes)

    def test_two_empty_indexes(self) -> None:
        self.assertFalse(diff_indexes(DigestIndex(), DigestIndex()).has_changes)

    def test_added_and_removed(self) -> None:
        old = index_of(entry("gone", b"g"))
        new = index_of(entry("new", b"n"))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, (entry("new", b"n"),))
        self.assertEqual(diff.removed, (entry("gone", b"g"),))
        self.assertTrue(diff.has_changes)

    def test_content_change_is_modified(self) -> None:
        old = index_of(entry("a", b"one"))
        new = index_of(entry("a", b"two"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, (ModifiedEntry("a", entry("a", b"one"), entry("a", b"two")),))
        self.assertEqual(diff.renamed, ())

    def test_mode_only_change_is_mode_changed(self) -> None:
        old = index_of(entry("run", b"x", 0o644))
        new = index_of(entry("run", b"x", 0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ())
        self.assertEqual(len(diff.mode_changed), 1)
        self.assertEqual(diff.mode_changed[0].new.mode, 0o755)
        self.assertTrue(diff.has_changes)

    def test_content_and_mode_change_counts_as_modified_only(self) -> None:
        old = index_of(entry("a", b"x", 0o644))
        new = index_of(entry("a", b"y", 0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_is_paired_by_digest(self) -> None:
        old = index_of(entry("old/name.txt", b"same"))
        new = index_of(entry("new/name.txt", b"same"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("old/name.txt", "new/name.txt", hashlib.sha256(b"same").hexdigest()),),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_detection_can_be_disabled(self) -> None:
        old = index_of(entry("old", b"same"))
        new = index_of(entry("new", b"same"))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)

    def test_rename_with_changed_content_is_not_paired(self) -> None:
        old = index_of(entry("old", b"one"))
        new = index_of(entry("new", b"two"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)

    def test_duplicate_digests_pair_in_path_order(self) -> None:
        old = index_of(entry("b_old", b"dup"), entry("a_old", b"dup"))
        new = index_of(entry("d_new", b"dup"), entry("c_new", b"dup"), entry("e_new", b"dup"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in diff.renamed],
            [("a_old", "c_new"), ("b_old", "d_new")],
        )
        self.assertEqual([e.path for e in diff.added], ["e_new"])
        self.assertEqual(diff.removed, ())

    def test_renames_sorted_by_old_path(self) -> None:
        old = index_of(entry("z", b"1"), entry("m", b"2"))
        new = index_of(entry("y", b"1"), entry("n", b"2"))
        diff = diff_indexes(old, new)
        self.assertEqual([r.old_path for r in diff.renamed], ["m", "z"])

    def test_diff_is_deterministic(self) -> None:
        old = index_of(entry("a", b"1"), entry("b", b"2"))
        new = index_of(entry("c", b"1"), entry("d", b"3"))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_rejects_non_index_arguments(self) -> None:
        index = index_of(entry("a"))
        with self.assertRaises(TypeError):
            diff_indexes([], index)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, None)  # type: ignore[arg-type]

    def test_rejects_non_bool_detect_renames(self) -> None:
        index = index_of(entry("a"))
        for value in (None, 0, 1, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    diff_indexes(index, index, detect_renames=value)  # type: ignore[arg-type]


class TestIndexDirectory(unittest.TestCase):
    def test_indexes_tree_with_relative_posix_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "sub" / "b.txt").write_bytes(b"beta")
            (root / "a.txt").write_bytes(b"alpha")
            index = index_directory(root)
            self.assertEqual(index.paths(), ("a.txt", "sub/b.txt"))
            self.assertEqual(index.get("sub/b.txt").sha256, SHA_B)  # type: ignore[union-attr]

    def test_accepts_str_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "f").write_bytes(b"alpha")
            self.assertEqual(index_directory(tmp).paths(), ("f",))

    def test_empty_directory_gives_empty_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(index_directory(tmp), DigestIndex())

    def test_ignore_applies_to_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "cache" / "x").write_bytes(b"1")
            (root / "keep").write_bytes(b"2")
            index = index_directory(root, ignore=["cache/**"])
            self.assertEqual(index.paths(), ("keep",))

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_records_permission_bits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "run.sh")
            script.write_bytes(b"#!/bin/sh\n")
            os.chmod(script, 0o755)
            self.assertEqual(index_directory(tmp).get("run.sh").mode, 0o755)  # type: ignore[union-attr]

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "target").write_bytes(b"t")
            os.symlink(Path(tmp, "target"), Path(tmp, "link"))
            with self.assertRaises(DigestIndexError):
                index_directory(tmp)

    def test_rejects_missing_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                index_directory(Path(tmp, "missing"))

    def test_rejects_file_as_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "f")
            target.write_bytes(b"")
            with self.assertRaises(DigestIndexError):
                index_directory(target)

    def test_rejects_wrong_root_type(self) -> None:
        with self.assertRaises(TypeError):
            index_directory(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_directory(b"/tmp")  # type: ignore[arg-type]


class TestDigestCorrectness(unittest.TestCase):
    def test_digest_matches_hashlib_for_binary_content(self) -> None:
        content = bytes(range(256)) * 3
        e = build_index([FileRecord("bin", content)]).entries[0]
        self.assertEqual(e.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(e.size, len(content))

    def test_same_content_same_digest_different_paths(self) -> None:
        index = build_index([FileRecord("a", b"same"), FileRecord("b", b"same")])
        self.assertEqual(index.entries[0].sha256, index.entries[1].sha256)


if __name__ == "__main__":
    unittest.main()
