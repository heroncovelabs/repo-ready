import dataclasses
import hashlib
import unittest

from repo_ready.d29a_digest_index_240 import (
    ALGORITHM,
    DEFAULT_MODE,
    VARIANT,
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    is_ignored,
    sha256_hex,
    validate_digest,
    validate_glob,
    validate_mode,
    validate_path,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def entry(path: str, digest: str = H_A, mode: int = DEFAULT_MODE) -> FileDigest:
    return FileDigest(path, digest, mode)


class TestSha256(unittest.TestCase):
    def test_known_vector(self) -> None:
        self.assertEqual(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )

    def test_bytearray_accepted(self) -> None:
        self.assertEqual(sha256_hex(bytearray(b"alpha")), H_A)

    def test_str_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            sha256_hex("alpha")

    def test_none_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            sha256_hex(None)

    def test_bytes_subclass_rejected(self) -> None:
        class MyBytes(bytes):
            pass

        with self.assertRaises(DigestIndexError):
            sha256_hex(MyBytes(b"x"))


class TestValidatePath(unittest.TestCase):
    def test_accepts_plain_relative_path(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_path("")

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"a", 1, ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_path(bad)

    def test_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_path("a\x00b")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_path("src\\a.py")

    def test_absolute_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_path("/etc/passwd")

    def test_dot_and_dotdot_parts_rejected(self) -> None:
        for bad in ("a/../b", "./a", "a/./b", "../a", "a//b", "a/"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_path(bad)


class TestValidateDigest(unittest.TestCase):
    def test_accepts_lowercase_hex(self) -> None:
        self.assertEqual(validate_digest(H_A), H_A)

    def test_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_digest(H_A.upper())

    def test_wrong_length_rejected(self) -> None:
        for bad in ("", "a" * 63, "a" * 65):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_digest(bad)

    def test_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_digest("g" * 64)

    def test_non_str_rejected(self) -> None:
        for bad in (None, 0, b"a" * 64, ["a" * 64]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_digest(bad)


class TestValidateMode(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(validate_mode(0), 0)
        self.assertEqual(validate_mode(0o7777), 0o7777)

    def test_out_of_range_rejected(self) -> None:
        for bad in (-1, 0o10000, 10**30):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_mode(bad)

    def test_bool_and_float_rejected(self) -> None:
        for bad in (True, False, 644.0, "644", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_mode(bad)


class TestValidateGlob(unittest.TestCase):
    def test_accepts_pattern(self) -> None:
        self.assertEqual(validate_glob("*.pyc"), "*.pyc")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_glob("")

    def test_backslash_and_nul_rejected(self) -> None:
        for bad in ("a\\b", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                validate_glob(bad)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_glob(["*.py"])


class TestFileDigest(unittest.TestCase):
    def test_default_mode(self) -> None:
        self.assertEqual(FileDigest("a", H_A).mode, DEFAULT_MODE)

    def test_to_dict_canonical(self) -> None:
        self.assertEqual(
            FileDigest("bin/run", H_A, 0o755).to_dict(),
            {"path": "bin/run", "digest": H_A, "mode": "0755"},
        )

    def test_invalid_fields_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileDigest("../x", H_A)
        with self.assertRaises(DigestIndexError):
            FileDigest("x", "bad")
        with self.assertRaises(DigestIndexError):
            FileDigest("x", H_A, True)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").path = "b"  # type: ignore[misc]


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.paths(), ())
        self.assertEqual(index.to_dict()["files"], [])
        self.assertEqual(index.to_dict()["variant"], VARIANT)
        self.assertEqual(index.to_dict()["algorithm"], ALGORITHM)

    def test_entries_sorted_by_path(self) -> None:
        index = DigestIndex((entry("z"), entry("a"), entry("m")))
        self.assertEqual(index.paths(), ("a", "m", "z"))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", H_B)))

    def test_list_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((("a", H_A),))  # type: ignore[arg-type]

    def test_get(self) -> None:
        index = DigestIndex((entry("a"),))
        self.assertEqual(index.get("a"), entry("a"))
        self.assertIsNone(index.get("b"))
        with self.assertRaises(DigestIndexError):
            index.get("../a")


class TestIsIgnored(unittest.TestCase):
    def test_matches_glob(self) -> None:
        self.assertTrue(is_ignored("build/out.o", ("build/*",)))
        self.assertFalse(is_ignored("src/a.py", ("*.pyc",)))

    def test_empty_ignore_matches_nothing(self) -> None:
        self.assertFalse(is_ignored("a", ()))

    def test_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ("*.pyc",)))

    def test_string_ignore_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", "*.pyc")

    def test_bad_glob_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ("",))


class TestBuildIndex(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        index = build_index({})
        self.assertEqual(index, DigestIndex())

    def test_builds_digests_and_default_mode(self) -> None:
        index = build_index({"b.txt": b"beta", "a.txt": b"alpha"})
        self.assertEqual(index.paths(), ("a.txt", "b.txt"))
        self.assertEqual(index.get("a.txt"), FileDigest("a.txt", H_A, DEFAULT_MODE))
        self.assertEqual(index.get("b.txt").digest, H_B)  # type: ignore[union-attr]

    def test_modes_applied(self) -> None:
        index = build_index({"run.sh": b"alpha"}, modes={"run.sh": 0o755})
        self.assertEqual(index.get("run.sh").mode, 0o755)  # type: ignore[union-attr]

    def test_mode_for_unknown_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes={"b": 0o644})

    def test_invalid_mode_value_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes={"a": 0o10000})

    def test_ignore_globs_exclude(self) -> None:
        index = build_index(
            {"a.py": b"alpha", "cache/x.pyc": b"beta", "b.pyc": b"gamma"},
            ignore=("*.pyc",),
        )
        self.assertEqual(index.paths(), ("a.py",))

    def test_ignored_file_still_validated(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"../x.pyc": b"alpha"}, ignore=("*.pyc",))

    def test_content_must_be_bytes(self) -> None:
        for bad in ("text", None, 3, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index({"a": bad})  # type: ignore[dict-item]

    def test_files_must_be_mapping(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([("a", b"x")])  # type: ignore[arg-type]

    def test_modes_must_be_mapping_or_none(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes=[("a", 0o644)])  # type: ignore[arg-type]

    def test_non_str_path_key_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({1: b"x"})  # type: ignore[dict-item]

    def test_ignore_must_be_collection_not_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, ignore="*.py")  # type: ignore[arg-type]

    def test_ignore_none_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, ignore=None)  # type: ignore[arg-type]

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = build_index({"a": b"alpha", "b": b"beta"})
        second = build_index({"b": b"beta", "a": b"alpha"})
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_empty_content_has_known_digest(self) -> None:
        index = build_index({"empty": b""})
        self.assertEqual(
            index.get("empty").digest,  # type: ignore[union-attr]
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )


class TestDiffIndexes(unittest.TestCase):
    def test_identical_is_clean(self) -> None:
        index = build_index({"a": b"alpha"})
        diff = diff_indexes(index, index)
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.is_clean)

    def test_empty_vs_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        old = build_index({"a": b"alpha"})
        new = build_index({"b": b"beta"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        diff = diff_indexes(build_index({"a": b"alpha"}), build_index({"a": b"beta"}))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_changed_only(self) -> None:
        old = build_index({"a": b"alpha"}, modes={"a": 0o644})
        new = build_index({"a": b"alpha"}, modes={"a": 0o755})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_clean)

    def test_rename_detected(self) -> None:
        diff = diff_indexes(build_index({"old.py": b"alpha"}), build_index({"new.py": b"alpha"}))
        self.assertEqual(diff.renamed, (RenamePair("old.py", "new.py", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_pairing_is_one_to_one_and_sorted(self) -> None:
        old = build_index({"x1": b"alpha", "x2": b"alpha"})
        new = build_index({"y1": b"alpha", "y2": b"alpha", "y3": b"alpha"})
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("x1", "y1", H_A), RenamePair("x2", "y2", H_A)),
        )
        self.assertEqual(diff.added, ("y3",))
        self.assertEqual(diff.removed, ())

    def test_extra_removal_not_paired(self) -> None:
        old = build_index({"x1": b"alpha", "x2": b"alpha"})
        new = build_index({"y1": b"alpha"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("x1", "y1", H_A),))
        self.assertEqual(diff.removed, ("x2",))

    def test_same_path_not_treated_as_rename(self) -> None:
        diff = diff_indexes(build_index({"a": b"alpha"}), build_index({"a": b"alpha", "b": b"beta"}))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))

    def test_rename_with_different_content_not_paired(self) -> None:
        diff = diff_indexes(build_index({"a": b"alpha"}), build_index({"b": b"beta"}))
        self.assertEqual(diff.renamed, ())

    def test_output_tuples_sorted(self) -> None:
        old = build_index({"c": b"1", "a": b"2", "b": b"3"})
        new = build_index({"e": b"4", "d": b"5"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.removed, ("a", "b", "c"))
        self.assertEqual(diff.added, ("d", "e"))

    def test_non_index_arguments_rejected(self) -> None:
        index = build_index({"a": b"alpha"})
        with self.assertRaises(DigestIndexError):
            diff_indexes({}, index)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, None)  # type: ignore[arg-type]

    def test_subclass_of_index_rejected(self) -> None:
        class Sub(DigestIndex):
            pass

        with self.assertRaises(DigestIndexError):
            diff_indexes(Sub(), DigestIndex())

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


if __name__ == "__main__":
    unittest.main()
