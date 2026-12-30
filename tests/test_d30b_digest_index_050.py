import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_050 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    format_index,
    is_ignored,
    make_index,
    mode_violations,
    parse_index,
    validate_path,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def entry(path: str, digest: str = DIGEST_A, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, digest, mode)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        item = entry("pkg/a.txt")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.mode = 0o755  # type: ignore[misc]

    def test_mode_boundaries(self) -> None:
        self.assertEqual(entry("a", mode=0).mode, 0)
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)
        for bad in (-1, 0o10000, True, 1.0, "644", None):
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                entry("a", mode=bad)  # type: ignore[arg-type]

    def test_invalid_sha256(self) -> None:
        for bad in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, DIGEST_A + "\n", None):
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                IndexEntry("a", bad, 0o644)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            entry("")


class TestValidatePath(unittest.TestCase):
    def test_accepts_normalized_relative_paths(self) -> None:
        for good in ("a", "a/b/c.txt", ".hidden", "dir with space/f", "..x/y..", "a.b"):
            with self.subTest(path=good):
                self.assertEqual(validate_path(good), good)

    def test_rejects_malformed_paths(self) -> None:
        bad_paths = (
            "", "/abs", "a//b", "a/", "./a", "a/./b", "../a", "a/..", ".", "..",
            "a\\b", "a\nb", "a\n", "a\x00b", "a\tb", "a\rb", "a\x7fb", None, 5,
        )
        for bad in bad_paths:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                validate_path(bad)


class TestIgnore(unittest.TestCase):
    def test_matches_full_path_and_parents(self) -> None:
        self.assertTrue(is_ignored("build/out/x.o", ["build"]))
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/node_modules/b/c", ["a/node_modules"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertFalse(is_ignored("X.PYC", ["*.pyc"]))

    def test_empty_globs_ignore_nothing(self) -> None:
        self.assertFalse(is_ignored("a/b", []))

    def test_invalid_globs(self) -> None:
        for bad in ([""], [None], ["a\n"], "*.pyc"):
            with self.subTest(globs=bad), self.assertRaises(DigestIndexError):
                is_ignored("a", bad)  # type: ignore[arg-type]

    def test_invalid_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("/a", ["*"])


class TestMakeIndex(unittest.TestCase):
    def test_sorts_and_filters(self) -> None:
        index = make_index([entry("z"), entry("a.pyc"), entry("m/n")], ignore=["*.pyc"])
        self.assertEqual([e.path for e in index], ["m/n", "z"])

    def test_empty(self) -> None:
        self.assertEqual(make_index([]), ())

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([entry("a"), entry("a", DIGEST_B)])
        with self.assertRaises(DigestIndexError):
            make_index([("a", DIGEST_A, 0o644)])  # type: ignore[list-item]


class TestCanonicalText(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = (entry("a b", DIGEST_B, 0o755), entry("a/c"), entry("z", mode=0))
        text = format_index(reversed(index))
        self.assertEqual(
            text,
            f"0755 {DIGEST_B} a b\n0644 {DIGEST_A} a/c\n0000 {DIGEST_A} z\n",
        )
        self.assertEqual(parse_index(text), index)

    def test_empty(self) -> None:
        self.assertEqual(format_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_path_may_start_with_space(self) -> None:
        self.assertEqual(parse_index(f"0644 {DIGEST_A}  a\n"), (entry(" a"),))

    def test_mode_boundaries(self) -> None:
        self.assertEqual(parse_index(f"7777 {DIGEST_A} a\n")[0].mode, 0o7777)
        self.assertEqual(parse_index(f"0000 {DIGEST_A} a\n")[0].mode, 0)

    def test_malformed_records(self) -> None:
        bad_texts = (
            f"0644 {DIGEST_A} a",  # missing final newline
            f"0644 {DIGEST_A} a\n\n",  # trailing empty line
            f"\n0644 {DIGEST_A} a\n",  # leading empty line
            "\n",
            f"644 {DIGEST_A} a\n",  # too few mode digits
            f"00644 {DIGEST_A} a\n",  # too many mode digits
            f"0800 {DIGEST_A} a\n",  # non-octal digit
            f"10000 {DIGEST_A} a\n",  # above 0o7777
            f"-644 {DIGEST_A} a\n",
            f"0644 {'A' * 64} a\n",
            f"0644 {'a' * 63} a\n",
            f"0644  {DIGEST_A} a\n",  # double separator
            f"0644 {DIGEST_A} \n",  # empty path
            f"0644 {DIGEST_A} /a\n",
            f"0644 {DIGEST_A} a/../b\n",
            f"0644 {DIGEST_A} a\r\n",
            f"0644\t{DIGEST_A} a\n",
            f"0644 {DIGEST_A}\n",
        )
        for bad in bad_texts:
            with self.subTest(text=bad), self.assertRaises(DigestIndexError):
                parse_index(bad)

    def test_rejects_unsorted_and_duplicate_lines(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"0644 {DIGEST_A} b\n0644 {DIGEST_A} a\n")
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"0644 {DIGEST_A} a\n0644 {DIGEST_B} a\n")

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, r"^line 2: malformed index record$"):
            parse_index(f"0644 {DIGEST_A} a\nbogus\n")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]


class TestModeViolations(unittest.TestCase):
    def test_reports_disallowed_modes_sorted(self) -> None:
        index = [entry("z", mode=0o777), entry("a", mode=0o755), entry("b", mode=0o600)]
        result = mode_violations(index, {0o644, 0o755})
        self.assertEqual([e.path for e in result], ["b", "z"])

    def test_empty_index(self) -> None:
        self.assertEqual(mode_violations([], [0o644]), ())

    def test_invalid_allowed(self) -> None:
        for bad in ([], [0o10000], [-1], [True], ["644"]):
            with self.subTest(allowed=bad), self.assertRaises(DigestIndexError):
                mode_violations([entry("a")], bad)  # type: ignore[arg-type]


class TestDiff(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes([], []).identical)
        index = [entry("a"), entry("b", DIGEST_B)]
        diff = diff_indexes(index, list(reversed(index)))
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))
        self.assertTrue(diff.identical)

    def test_added_removed_modified(self) -> None:
        old = [entry("keep"), entry("gone", DIGEST_B), entry("edit")]
        new = [entry("keep"), entry("edit", DIGEST_C), entry("new", DIGEST_C)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual((diff.mode_changed, diff.renamed), ((), ()))
        self.assertFalse(diff.identical)

    def test_mode_change(self) -> None:
        old, new = [entry("s", mode=0o644)], [entry("s", mode=0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("s", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertTrue(diff_indexes(old, new, check_modes=False).identical)

    def test_rename_pairing(self) -> None:
        old = [entry("old.txt", DIGEST_B)]
        new = [entry("new.txt", DIGEST_B, 0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old.txt", "new.txt"),))
        self.assertEqual((diff.added, diff.removed), ((), ()))
        self.assertEqual(diff.mode_changed, (ModeChange("new.txt", 0o644, 0o755),))

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = [entry("o2"), entry("o1"), entry("o3"), entry("x", DIGEST_B)]
        new = [entry("n2"), entry("n1"), entry("y", DIGEST_C)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("o1", "n1"), Rename("o2", "n2")))
        self.assertEqual(diff.removed, ("o3", "x"))
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff, diff_indexes(list(reversed(old)), list(reversed(new))))

    def test_rename_detection_disabled(self) -> None:
        diff = diff_indexes([entry("a")], [entry("b")], detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_rejects_invalid_indexes(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], ["a"])  # type: ignore[list-item]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_builds_sorted_index_with_digests_and_modes(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(self.root)
        self.assertEqual(
            index,
            (
                IndexEntry("a/empty", hashlib.sha256(b"").hexdigest(), 0o644),
                IndexEntry("a/run.sh", hashlib.sha256(b"#!/bin/sh\n").hexdigest(), 0o755),
                IndexEntry("b.txt", hashlib.sha256(b"beta\n").hexdigest(), 0o644),
            ),
        )
        self.assertEqual(index, build_index(str(self.root)))

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"x")
        self.write("keep.pyc", b"x")
        self.write("build/deep/out.o", b"x")
        self.write("src/build.py", b"x")
        index = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual([e.path for e in index], ["keep.py", "src/build.py"])

    def test_empty_directory(self) -> None:
        (self.root / "sub").mkdir()
        self.assertEqual(build_index(self.root), ())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real", b"x")
        (self.root / "link").symlink_to("real")
        self.assertEqual([e.path for e in build_index(self.root)], ["real"])

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root)[0].sha256, hashlib.sha256(data).hexdigest())

    def test_rejects_missing_or_file_root(self) -> None:
        self.write("f", b"x")
        for bad in (self.root / "missing", self.root / "f"):
            with self.subTest(root=bad), self.assertRaisesRegex(DigestIndexError, "root is not a directory"):
                build_index(bad)

    def test_rejects_invalid_globs(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_build_format_parse_diff_round_trip(self) -> None:
        self.write("a.txt", b"alpha")
        before = build_index(self.root)
        os.rename(self.root / "a.txt", self.root / "b.txt")
        after = build_index(self.root)
        self.assertEqual(parse_index(format_index(before)), before)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (Rename("a.txt", "b.txt"),))


if __name__ == "__main__":
    unittest.main()
