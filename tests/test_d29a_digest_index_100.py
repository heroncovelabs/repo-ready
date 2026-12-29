import hashlib
import unittest

from repo_ready.d29a_digest_index_100 import (
    DEFAULT_ALLOWED_MODES,
    DEFAULT_MODE,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    canonical_text,
    diff_indexes,
    find_mode_violations,
    index_digest,
    is_ignored,
    sha256_hex,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def rec(path, digest=H_A, mode=DEFAULT_MODE, size=5):
    return FileRecord(path=path, digest=digest, mode=mode, size=size)


class TestSha256Hex(unittest.TestCase):
    def test_matches_hashlib(self):
        self.assertEqual(sha256_hex(b"alpha"), H_A)

    def test_accepts_bytearray(self):
        self.assertEqual(sha256_hex(bytearray(b"alpha")), H_A)

    def test_empty_content(self):
        self.assertEqual(sha256_hex(b""), hashlib.sha256(b"").hexdigest())

    def test_rejects_str(self):
        with self.assertRaises(TypeError):
            sha256_hex("alpha")

    def test_rejects_none(self):
        with self.assertRaises(TypeError):
            sha256_hex(None)


class TestFileRecordValidation(unittest.TestCase):
    def test_valid_record(self):
        r = rec("a/b.txt")
        self.assertEqual((r.path, r.digest, r.mode, r.size), ("a/b.txt", H_A, DEFAULT_MODE, 5))

    def test_default_mode_and_size(self):
        r = FileRecord(path="x", digest=H_A)
        self.assertEqual((r.mode, r.size), (DEFAULT_MODE, 0))

    def test_path_must_be_str(self):
        with self.assertRaises(TypeError):
            rec(b"a")

    def test_path_empty(self):
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_path_absolute(self):
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_path_backslash(self):
        with self.assertRaises(DigestIndexError):
            rec("a\\b")

    def test_path_trailing_slash(self):
        with self.assertRaises(DigestIndexError):
            rec("a/")

    def test_path_dot_segments(self):
        for bad in ("./a", "a/../b", "a//b", "."):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_path_control_characters(self):
        for bad in ("a\nb", "a\x00b", "a\tb", "a\x7fb"):
            with self.subTest(path=repr(bad)), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_path_lone_surrogate(self):
        with self.assertRaises(DigestIndexError):
            rec("bad\ud800name")

    def test_path_with_spaces_and_unicode_is_fine(self):
        self.assertEqual(rec("dir name/caf\u00e9.txt").path, "dir name/caf\u00e9.txt")

    def test_digest_must_be_str(self):
        with self.assertRaises(TypeError):
            FileRecord(path="a", digest=bytes.fromhex(H_A))

    def test_digest_uppercase_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", digest=H_A.upper())

    def test_digest_wrong_length_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", digest=H_A[:-1])

    def test_digest_non_hex_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", digest="z" * 64)

    def test_digest_trailing_newline_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", digest=H_A + "\n")

    def test_mode_bool_rejected(self):
        with self.assertRaises(TypeError):
            rec("a", mode=True)

    def test_mode_float_rejected(self):
        with self.assertRaises(TypeError):
            rec("a", mode=420.0)

    def test_mode_negative_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", mode=-1)

    def test_mode_too_large_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", mode=0o10000)

    def test_mode_huge_int_rejected_without_overflow(self):
        with self.assertRaises(DigestIndexError):
            rec("a", mode=10**400)

    def test_mode_boundaries(self):
        self.assertEqual(rec("a", mode=0).mode, 0)
        self.assertEqual(rec("a", mode=0o7777).mode, 0o7777)

    def test_size_bool_rejected(self):
        with self.assertRaises(TypeError):
            rec("a", size=False)

    def test_size_negative_rejected(self):
        with self.assertRaises(DigestIndexError):
            rec("a", size=-1)

    def test_size_str_rejected(self):
        with self.assertRaises(TypeError):
            rec("a", size="5")

    def test_size_huge_int_accepted(self):
        self.assertEqual(rec("a", size=10**400).size, 10**400)

    def test_records_are_frozen(self):
        with self.assertRaises(AttributeError):
            rec("a").path = "b"


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self):
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.entries, ())

    def test_entries_sorted_by_path(self):
        idx = DigestIndex(entries=(rec("b"), rec("a"), rec("a/z")))
        self.assertEqual([r.path for r in idx.entries], ["a", "a/z", "b"])

    def test_entries_must_be_tuple(self):
        with self.assertRaises(TypeError):
            DigestIndex(entries=[rec("a")])

    def test_entries_must_hold_records(self):
        with self.assertRaises(TypeError):
            DigestIndex(entries=(("a", H_A),))

    def test_duplicate_paths_rejected(self):
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(rec("a"), rec("a", digest=H_B)))

    def test_get_found_and_missing(self):
        idx = DigestIndex(entries=(rec("a"),))
        self.assertEqual(idx.get("a").digest, H_A)
        self.assertIsNone(idx.get("b"))

    def test_get_validates_path(self):
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")

    def test_get_rejects_non_str(self):
        with self.assertRaises(TypeError):
            DigestIndex().get(None)


class TestIsIgnored(unittest.TestCase):
    def test_no_globs(self):
        self.assertFalse(is_ignored("a.py"))

    def test_basename_glob_matches_nested(self):
        self.assertTrue(is_ignored("pkg/sub/mod.pyc", ["*.pyc"]))

    def test_glob_with_slash_matches_full_path_only(self):
        self.assertTrue(is_ignored("build/out.bin", ["build/*"]))
        self.assertFalse(is_ignored("src/build/out.bin", ["build/*"]))

    def test_exact_name(self):
        self.assertTrue(is_ignored("x/.DS_Store", [".DS_Store"]))

    def test_case_sensitive(self):
        self.assertFalse(is_ignored("README.md", ["readme.md"]))

    def test_glob_must_be_list_or_tuple(self):
        with self.assertRaises(TypeError):
            is_ignored("a", "*.py")

    def test_empty_glob_rejected(self):
        with self.assertRaises(DigestIndexError):
            is_ignored("a", [""])

    def test_glob_non_str_rejected(self):
        with self.assertRaises(TypeError):
            is_ignored("a", [["*.py"]])

    def test_absolute_glob_rejected(self):
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["/tmp/*"])

    def test_glob_control_char_rejected(self):
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["*\n"])

    def test_path_validated_even_without_globs(self):
        with self.assertRaises(DigestIndexError):
            is_ignored("a/../b")


class TestBuildIndex(unittest.TestCase):
    def test_happy_path(self):
        idx = build_index({"b.txt": b"beta", "a.txt": b"alpha"})
        self.assertEqual([r.path for r in idx.entries], ["a.txt", "b.txt"])
        a = idx.get("a.txt")
        self.assertEqual((a.digest, a.mode, a.size), (H_A, DEFAULT_MODE, 5))

    def test_empty_mapping_gives_empty_index(self):
        self.assertEqual(build_index({}), DigestIndex())

    def test_empty_content_file(self):
        idx = build_index({"empty": b""})
        self.assertEqual(idx.get("empty").size, 0)
        self.assertEqual(idx.get("empty").digest, hashlib.sha256(b"").hexdigest())

    def test_bytearray_content(self):
        self.assertEqual(build_index({"a.txt": bytearray(b"alpha")}).get("a.txt").digest, H_A)

    def test_modes_applied(self):
        idx = build_index({"run.sh": b"alpha"}, modes={"run.sh": 0o755})
        self.assertEqual(idx.get("run.sh").mode, 0o755)

    def test_mode_for_unknown_path_rejected(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes={"b": 0o644})

    def test_invalid_mode_value_rejected(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes={"a": 0o77777})

    def test_mode_type_rejected(self):
        with self.assertRaises(TypeError):
            build_index({"a": b"x"}, modes={"a": "644"})

    def test_modes_must_be_mapping(self):
        with self.assertRaises(TypeError):
            build_index({"a": b"x"}, modes=[("a", 0o644)])

    def test_files_must_be_mapping(self):
        with self.assertRaises(TypeError):
            build_index([("a", b"x")])

    def test_content_must_be_bytes(self):
        with self.assertRaises(TypeError):
            build_index({"a": "text"})

    def test_content_none_rejected(self):
        with self.assertRaises(TypeError):
            build_index({"a": None})

    def test_bad_path_key_rejected(self):
        with self.assertRaises(DigestIndexError):
            build_index({"../escape": b"x"})

    def test_non_str_path_key_rejected(self):
        with self.assertRaises(TypeError):
            build_index({1: b"x"})

    def test_ignore_removes_matches(self):
        idx = build_index({"a.py": b"1", "a.pyc": b"2", "d/b.pyc": b"3"}, ignore=["*.pyc"])
        self.assertEqual([r.path for r in idx.entries], ["a.py"])

    def test_ignore_none_keeps_all(self):
        self.assertEqual(len(build_index({"a": b"1"}, ignore=None)), 1)

    def test_ignore_empty_tuple_keeps_all(self):
        self.assertEqual(len(build_index({"a": b"1"}, ignore=())), 1)

    def test_ignore_wrong_type_rejected(self):
        with self.assertRaises(TypeError):
            build_index({"a": b"1"}, ignore="*.py")

    def test_ignored_malformed_content_still_rejected(self):
        with self.assertRaises(TypeError):
            build_index({"a.pyc": 12}, ignore=["*.pyc"])

    def test_ignored_bad_mode_still_rejected(self):
        with self.assertRaises(DigestIndexError):
            build_index({"a.pyc": b"x"}, modes={"a.pyc": -1}, ignore=["*.pyc"])

    def test_ignore_everything_gives_empty_index(self):
        self.assertEqual(build_index({"a": b"1"}, ignore=["*"]), DigestIndex())

    def test_deterministic_regardless_of_insertion_order(self):
        one = build_index({"x": b"1", "y": b"2", "z/w": b"3"})
        two = build_index({"z/w": b"3", "y": b"2", "x": b"1"})
        self.assertEqual(one, two)
        self.assertEqual(index_digest(one), index_digest(two))


class TestFindModeViolations(unittest.TestCase):
    def test_default_allowed_modes(self):
        idx = DigestIndex(entries=(rec("a", mode=0o644), rec("b", mode=0o755), rec("c", mode=0o777)))
        self.assertEqual([r.path for r in find_mode_violations(idx)], ["c"])
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))

    def test_custom_allowed(self):
        idx = DigestIndex(entries=(rec("a", mode=0o600), rec("b", mode=0o644)))
        self.assertEqual([r.path for r in find_mode_violations(idx, [0o600])], ["b"])

    def test_empty_allowed_flags_everything(self):
        idx = DigestIndex(entries=(rec("a"),))
        self.assertEqual(len(find_mode_violations(idx, [])), 1)

    def test_no_violations_empty_tuple(self):
        self.assertEqual(find_mode_violations(DigestIndex()), ())

    def test_index_type_checked(self):
        with self.assertRaises(TypeError):
            find_mode_violations([rec("a")])

    def test_allowed_must_not_be_str(self):
        with self.assertRaises(TypeError):
            find_mode_violations(DigestIndex(), "644")

    def test_allowed_must_be_iterable(self):
        with self.assertRaises(TypeError):
            find_mode_violations(DigestIndex(), 644)

    def test_allowed_bad_value_rejected(self):
        with self.assertRaises(DigestIndexError):
            find_mode_violations(DigestIndex(), [0o10000])

    def test_allowed_bool_rejected(self):
        with self.assertRaises(TypeError):
            find_mode_violations(DigestIndex(), [True])


class TestCanonicalText(unittest.TestCase):
    def test_empty_index_is_empty_text(self):
        self.assertEqual(canonical_text(DigestIndex()), "")

    def test_line_format(self):
        idx = DigestIndex(entries=(rec("b.sh", digest=H_B, mode=0o755, size=4),))
        self.assertEqual(canonical_text(idx), f"{H_B}  0755  4  b.sh\n")

    def test_sorted_by_path(self):
        idx = build_index({"z": b"1", "a": b"2"})
        lines = canonical_text(idx).splitlines()
        self.assertTrue(lines[0].endswith("  a"))
        self.assertTrue(lines[1].endswith("  z"))

    def test_type_checked(self):
        with self.assertRaises(TypeError):
            canonical_text({})

    def test_index_digest_is_sha256_of_text(self):
        idx = build_index({"a": b"alpha"})
        self.assertEqual(index_digest(idx), hashlib.sha256(canonical_text(idx).encode()).hexdigest())

    def test_index_digest_empty(self):
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_index_digest_changes_with_mode(self):
        a = build_index({"a": b"alpha"})
        b = build_index({"a": b"alpha"}, modes={"a": 0o755})
        self.assertNotEqual(index_digest(a), index_digest(b))

    def test_index_digest_type_checked(self):
        with self.assertRaises(TypeError):
            index_digest(None)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_is_empty(self):
        idx = build_index({"a": b"alpha"})
        d = diff_indexes(idx, idx)
        self.assertTrue(d.is_empty)
        self.assertIsInstance(d, IndexDiff)

    def test_both_empty(self):
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added(self):
        d = diff_indexes(DigestIndex(), build_index({"a": b"alpha"}))
        self.assertEqual(d.added, ("a",))
        self.assertEqual(d.removed, ())

    def test_removed(self):
        d = diff_indexes(build_index({"a": b"alpha"}), DigestIndex())
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(d.added, ())

    def test_modified_content(self):
        d = diff_indexes(build_index({"a": b"alpha"}), build_index({"a": b"beta"}))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.renamed, ())

    def test_mode_changed_only(self):
        old = build_index({"a": b"alpha"})
        new = build_index({"a": b"alpha"}, modes={"a": 0o755})
        d = diff_indexes(old, new)
        self.assertEqual(d.mode_changed, (ModeChange(path="a", old_mode=0o644, new_mode=0o755),))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.is_empty)

    def test_modified_and_mode_changed_together(self):
        old = build_index({"a": b"alpha"})
        new = build_index({"a": b"beta"}, modes={"a": 0o600})
        d = diff_indexes(old, new)
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_detected(self):
        old = build_index({"old.txt": b"alpha"})
        new = build_index({"new.txt": b"alpha"})
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", H_A, 0o644),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_requires_same_mode(self):
        old = build_index({"old": b"alpha"})
        new = build_index({"new": b"alpha"}, modes={"new": 0o755})
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("old",))

    def test_rename_pairing_is_deterministic_by_sorted_path(self):
        old = build_index({"x1": b"same", "x2": b"same"})
        new = build_index({"y2": b"same"})
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("x1", "y2", hashlib.sha256(b"same").hexdigest(), 0o644),))
        self.assertEqual(d.removed, ("x2",))

    def test_two_renames_of_same_content(self):
        old = build_index({"p": b"same", "q": b"same"})
        new = build_index({"r": b"same", "s": b"same"})
        d = diff_indexes(old, new)
        self.assertEqual([(p.old_path, p.new_path) for p in d.renamed], [("p", "r"), ("q", "s")])
        self.assertTrue(d.added == () and d.removed == ())

    def test_renamed_content_changed_is_not_rename(self):
        d = diff_indexes(build_index({"a": b"alpha"}), build_index({"b": b"beta"}))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("b",))
        self.assertEqual(d.removed, ("a",))

    def test_all_kinds_together_sorted(self):
        old = build_index({"keep": b"k", "gone": b"g", "change": b"1", "moved": b"m"})
        new = build_index({"keep": b"k", "change": b"2", "fresh": b"f", "moved2": b"m"})
        d = diff_indexes(old, new)
        self.assertEqual(d.modified, ("change",))
        self.assertEqual(d.added, ("fresh",))
        self.assertEqual(d.removed, ("gone",))
        self.assertEqual(d.renamed, (RenamePair("moved", "moved2", hashlib.sha256(b"m").hexdigest(), 0o644),))

    def test_diff_type_checked(self):
        with self.assertRaises(TypeError):
            diff_indexes({}, DigestIndex())
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)

    def test_diff_is_direction_sensitive(self):
        d = diff_indexes(build_index({"a": b"x"}), DigestIndex())
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(diff_indexes(DigestIndex(), build_index({"a": b"x"})).added, ("a",))


if __name__ == "__main__":
    unittest.main()
