import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_020 import (
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    format_index,
    index_sha256,
    parse_index,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()
SHA_C = hashlib.sha256(b"c").hexdigest()


def entry(path: str, sha: str = SHA_A, mode: int = 0o644, size: int = 1) -> DigestEntry:
    return DigestEntry(path, sha, mode, size)


def index(*entries: DigestEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class TestDigestEntry(unittest.TestCase):
    def test_valid_entry_is_stored(self) -> None:
        e = entry("src/a.py", SHA_A, 0o755, 10)
        self.assertEqual((e.path, e.sha256, e.mode, e.size), ("src/a.py", SHA_A, 0o755, 10))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").path = "b"  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry(b"a", SHA_A, 0o644, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestEntry(["a"], SHA_A, 0o644, 1)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("/etc/passwd")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("dir/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("dir\\file")

    def test_dotdot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a/../b")

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("./a")

    def test_empty_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a//b")

    def test_control_character_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\nb")
        with self.assertRaises(DigestIndexError):
            entry("a\x7fb")

    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a", bytes(32), 0o644, 1)  # type: ignore[arg-type]

    def test_sha256_must_be_64_lowercase_hex(self) -> None:
        for bad in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestEntry("a", bad, 0o644, 1)

    def test_sha256_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestEntry("a", SHA_A + "\n", 0o644, 1)

    def test_mode_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a", SHA_A, "0644", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestEntry("a", SHA_A, True, 1)  # type: ignore[arg-type]

    def test_mode_range_boundaries(self) -> None:
        self.assertEqual(entry("a", mode=0).mode, 0)
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)
        with self.assertRaises(DigestIndexError):
            entry("a", mode=-1)
        with self.assertRaises(DigestIndexError):
            entry("a", mode=0o10000)

    def test_size_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            DigestEntry("a", SHA_A, 0o644, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestEntry("a", SHA_A, 0o644, False)  # type: ignore[arg-type]

    def test_size_range_boundaries(self) -> None:
        self.assertEqual(entry("a", size=0).size, 0)
        self.assertEqual(entry("a", size=2**63 - 1).size, 2**63 - 1)
        with self.assertRaises(DigestIndexError):
            entry("a", size=-1)
        with self.assertRaises(DigestIndexError):
            entry("a", size=2**63)

    def test_huge_integer_is_a_digest_error_not_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a", size=10**400)
        with self.assertRaises(DigestIndexError):
            entry("a", mode=10**400)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(len(DigestIndex()), 0)
        self.assertEqual(list(DigestIndex()), [])

    def test_from_entries_sorts_by_path(self) -> None:
        idx = index(entry("b"), entry("a/z"), entry("a"))
        self.assertEqual([e.path for e in idx], ["a", "a/z", "b"])

    def test_from_entries_accepts_generator(self) -> None:
        idx = DigestIndex.from_entries(entry(p) for p in ("y", "x"))
        self.assertEqual([e.path for e in idx], ["x", "y"])

    def test_from_entries_accepts_empty_iterable(self) -> None:
        self.assertEqual(DigestIndex.from_entries([]), DigestIndex())

    def test_from_entries_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries("abc")  # type: ignore[arg-type]

    def test_from_entries_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex.from_entries(entry("a"))  # type: ignore[arg-type]

    def test_from_entries_rejects_non_entry_items(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries([entry("a"), ["b"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            DigestIndex.from_entries([("a", SHA_A, 0o644, 1)])  # type: ignore[list-item]

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", sha=SHA_B))

    def test_constructor_requires_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex(None)  # type: ignore[arg-type]

    def test_constructor_rejects_unsorted_tuple(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))

    def test_constructor_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((entry("a"), "b"))  # type: ignore[arg-type]

    def test_get_returns_entry_or_none(self) -> None:
        idx = index(entry("a"), entry("b"))
        self.assertEqual(idx.get("b"), entry("b"))
        self.assertIsNone(idx.get("c"))
        self.assertIsNone(DigestIndex().get("a"))

    def test_get_validates_path(self) -> None:
        with self.assertRaises(TypeError):
            index().get(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            index().get("../x")


class TestFormatAndParse(unittest.TestCase):
    def test_format_canonical_line(self) -> None:
        idx = index(entry("src/a b.py", SHA_A, 0o755, 12))
        self.assertEqual(format_index(idx), f"{SHA_A} 0755 12 src/a b.py\n")

    def test_format_empty_index_is_empty_text(self) -> None:
        self.assertEqual(format_index(DigestIndex()), "")

    def test_format_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            format_index([entry("a")])  # type: ignore[arg-type]

    def test_round_trip(self) -> None:
        idx = index(entry("a", SHA_A, 0o600, 0), entry("b/c", SHA_B, 0o4755, 99))
        self.assertEqual(parse_index(format_index(idx)), idx)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_index(b"")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_index(None)  # type: ignore[arg-type]

    def test_parse_requires_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 1 a")

    def test_parse_rejects_trailing_extra_newline(self) -> None:
        # An empty line is a record with too few fields.
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 1 a\n\n")

    def test_parse_rejects_wrong_field_count(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 1\n")

    def test_parse_rejects_bad_sha(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{'X' * 64} 0644 1 a\n")

    def test_parse_rejects_bad_mode(self) -> None:
        for bad in ("644", "00644", "0x44", "0o644", "-644", "0800"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                parse_index(f"{SHA_A} {bad} 1 a\n")

    def test_parse_rejects_bad_size(self) -> None:
        for bad in ("", "-1", "+1", "1.0", "1_0", " 1"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                parse_index(f"{SHA_A} 0644 {bad} a\n")

    def test_parse_rejects_oversized_size_without_crashing(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 {'9' * 30} a\n")

    def test_parse_rejects_unsorted_lines(self) -> None:
        text = f"{SHA_A} 0644 1 b\n{SHA_A} 0644 1 a\n"
        with self.assertRaises(DigestIndexError):
            parse_index(text)

    def test_parse_rejects_duplicate_lines(self) -> None:
        text = f"{SHA_A} 0644 1 a\n{SHA_B} 0644 1 a\n"
        with self.assertRaises(DigestIndexError):
            parse_index(text)

    def test_parse_rejects_invalid_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 1 ../a\n")

    def test_parse_keeps_spaces_in_path(self) -> None:
        idx = parse_index(f"{SHA_A} 0644 1 my dir/file name.txt\n")
        self.assertEqual(idx.entries[0].path, "my dir/file name.txt")

    def test_index_sha256_is_stable_and_matches_text(self) -> None:
        idx = index(entry("a"))
        expected = hashlib.sha256(format_index(idx).encode()).hexdigest()
        self.assertEqual(index_sha256(idx), expected)
        self.assertEqual(index_sha256(index(entry("a"))), index_sha256(idx))

    def test_index_sha256_changes_with_mode(self) -> None:
        self.assertNotEqual(index_sha256(index(entry("a", mode=0o644))), index_sha256(index(entry("a", mode=0o755))))

    def test_index_sha256_of_empty_index(self) -> None:
        self.assertEqual(index_sha256(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_index_sha256_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            index_sha256(None)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int | None = None) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_hashes_files_recursively_in_sorted_order(self) -> None:
        self.write("z.txt", b"z")
        self.write("sub/a.txt", b"a")
        self.write("a.txt", b"a")
        idx = build_index(self.root)
        self.assertEqual([e.path for e in idx], ["a.txt", "sub/a.txt", "z.txt"])
        self.assertEqual(idx.get("a.txt").sha256, SHA_A)  # type: ignore[union-attr]
        self.assertEqual(idx.get("sub/a.txt").size, 1)  # type: ignore[union-attr]

    def test_empty_file_hash(self) -> None:
        self.write("empty", b"")
        e = build_index(self.root).get("empty")
        self.assertEqual(e, DigestEntry("empty", hashlib.sha256(b"").hexdigest(), e.mode, 0))  # type: ignore[union-attr]

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big", data)
        e = build_index(self.root).get("big")
        self.assertEqual(e.sha256, hashlib.sha256(data).hexdigest())  # type: ignore[union-attr]
        self.assertEqual(e.size, len(data))  # type: ignore[union-attr]

    def test_mode_is_permission_bits(self) -> None:
        self.write("run.sh", b"#!/bin/sh\n", 0o755)
        self.write("plain", b"p", 0o600)
        idx = build_index(self.root)
        self.assertEqual(idx.get("run.sh").mode, 0o755)  # type: ignore[union-attr]
        self.assertEqual(idx.get("plain").mode, 0o600)  # type: ignore[union-attr]

    def test_ignore_basename_glob(self) -> None:
        self.write("keep.py", b"a")
        self.write("skip.pyc", b"b")
        self.write("pkg/mod.pyc", b"c")
        idx = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual([e.path for e in idx], ["keep.py"])

    def test_ignore_full_path_glob(self) -> None:
        self.write("docs/a.md", b"a")
        self.write("docs/sub/b.md", b"b")
        self.write("other.md", b"c")
        idx = build_index(self.root, ignore=["docs/*.md"])
        # fnmatch semantics: '*' also crosses '/', so docs/sub/b.md matches too.
        self.assertEqual([e.path for e in idx], ["other.md"])
        idx = build_index(self.root, ignore=["docs/?.md"])
        self.assertEqual([e.path for e in idx], ["docs/sub/b.md", "other.md"])

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.write("build/out/x.bin", b"x")
        self.write("src/a.py", b"a")
        idx = build_index(self.root, ignore=["build"])
        self.assertEqual([e.path for e in idx], ["src/a.py"])

    def test_ignore_pattern_with_slash_does_not_match_basename(self) -> None:
        self.write("a/secret.txt", b"s")
        self.write("secret.txt", b"t")
        idx = build_index(self.root, ignore=["a/secret.txt"])
        self.assertEqual([e.path for e in idx], ["secret.txt"])

    def test_ignore_accepts_tuple_and_generator(self) -> None:
        self.write("a.log", b"a")
        self.write("b.tmp", b"b")
        self.write("c.py", b"c")
        self.assertEqual([e.path for e in build_index(self.root, ignore=("*.log",))], ["b.tmp", "c.py"])
        self.assertEqual([e.path for e in build_index(self.root, ignore=(p for p in ["*.log", "*.tmp"]))], ["c.py"])

    def test_ignore_none_means_no_patterns(self) -> None:
        self.write("a", b"a")
        self.assertEqual(len(build_index(self.root, ignore=None)), 1)

    def test_ignore_empty_list_means_no_patterns(self) -> None:
        self.write("a", b"a")
        self.assertEqual(len(build_index(self.root, ignore=[])), 1)

    def test_ignore_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.py")  # type: ignore[arg-type]

    def test_ignore_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_ignore_rejects_non_str_items(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[["*.py"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[b"*.py"])  # type: ignore[list-item]

    def test_ignore_rejects_empty_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_rejects_nul_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])

    def test_root_accepts_path_object_and_str(self) -> None:
        self.write("a", b"a")
        self.assertEqual(build_index(self.root), build_index(str(self.root)))

    def test_root_must_be_path_like(self) -> None:
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(3)  # type: ignore[arg-type]

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")

    def test_symlinks_are_skipped(self) -> None:
        self.write("target", b"t")
        try:
            os.symlink(self.root / "target", self.root / "link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root)], ["target"])

    def test_build_is_deterministic(self) -> None:
        for i in range(5):
            self.write(f"d{i % 2}/f{i}.txt", bytes([i]))
        self.assertEqual(build_index(self.root), build_index(self.root))
        self.assertEqual(index_sha256(build_index(self.root)), index_sha256(build_index(self.root)))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = index(entry("a"), entry("b"))
        d = diff_indexes(idx, idx)
        self.assertTrue(d.is_clean)
        self.assertEqual(d, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        d = diff_indexes(index(entry("a", SHA_A)), index(entry("b", SHA_B)))
        self.assertEqual(d.added, ("b",))
        self.assertEqual(d.removed, ("a",))
        self.assertFalse(d.is_clean)

    def test_modified_content(self) -> None:
        d = diff_indexes(index(entry("a", SHA_A)), index(entry("a", SHA_B)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.renamed, ())

    def test_mode_change_detected_by_default(self) -> None:
        d = diff_indexes(index(entry("a", mode=0o644)), index(entry("a", mode=0o755)))
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.is_clean)

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        d = diff_indexes(index(entry("a", mode=0o644)), index(entry("a", mode=0o755)), check_mode=False)
        self.assertTrue(d.is_clean)
        self.assertEqual(d.mode_changed, ())

    def test_check_mode_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=None)  # type: ignore[arg-type]

    def test_rename_is_paired_by_digest(self) -> None:
        d = diff_indexes(index(entry("old.txt", SHA_A)), index(entry("new.txt", SHA_A)))
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt"),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())
        self.assertFalse(d.is_clean)

    def test_rename_with_changed_mode_is_not_paired_when_checking_mode(self) -> None:
        d = diff_indexes(index(entry("old", SHA_A, 0o644)), index(entry("new", SHA_A, 0o755)))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("old",))

    def test_rename_with_changed_mode_is_paired_when_not_checking_mode(self) -> None:
        d = diff_indexes(index(entry("old", SHA_A, 0o644)), index(entry("new", SHA_A, 0o755)), check_mode=False)
        self.assertEqual(d.renamed, (RenamePair("old", "new"),))

    def test_rename_pairing_is_sorted_and_one_to_one(self) -> None:
        old = index(entry("x1", SHA_A), entry("x2", SHA_A))
        new = index(entry("y2", SHA_A), entry("y1", SHA_A), entry("y3", SHA_A))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("x1", "y1"), RenamePair("x2", "y2")))
        self.assertEqual(d.added, ("y3",))
        self.assertEqual(d.removed, ())

    def test_rename_does_not_pair_different_content(self) -> None:
        d = diff_indexes(index(entry("a", SHA_A)), index(entry("b", SHA_B)))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("b",))
        self.assertEqual(d.removed, ("a",))

    def test_rename_and_modified_together(self) -> None:
        old = index(entry("a", SHA_A), entry("gone", SHA_C), entry("m", SHA_A))
        new = index(entry("b", SHA_C), entry("m", SHA_B))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("gone", "b"),))
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(d.modified, ("m",))
        self.assertEqual(d.added, ())

    def test_result_tuples_are_sorted(self) -> None:
        old = index(entry("c", SHA_A), entry("d", SHA_B))
        new = index(entry("e", SHA_B), entry("f", SHA_C), entry("g", SHA_C))
        d = diff_indexes(old, new)
        self.assertEqual(d.added, tuple(sorted(d.added)))
        self.assertEqual(d.removed, tuple(sorted(d.removed)))
        self.assertEqual(d.renamed, (RenamePair("d", "e"),))

    def test_diff_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), "x")  # type: ignore[arg-type]

    def test_diff_is_deterministic(self) -> None:
        old = index(entry("a", SHA_A), entry("b", SHA_B))
        new = index(entry("c", SHA_A), entry("d", SHA_C))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_end_to_end_directory_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"same")
            (root / "b.txt").write_bytes(b"old")
            (root / "run").write_bytes(b"x")
            os.chmod(root / "run", 0o644)
            before = build_index(root)
            (root / "a.txt").rename(root / "renamed.txt")
            (root / "b.txt").write_bytes(b"new")
            os.chmod(root / "run", 0o755)
            after = build_index(root, ignore=["*.tmp"])
            d = diff_indexes(before, after)
            self.assertEqual(d.renamed, (RenamePair("a.txt", "renamed.txt"),))
            self.assertEqual(d.modified, ("b.txt",))
            self.assertEqual(d.mode_changed, ("run",))
            self.assertEqual(d.added, ())
            self.assertEqual(d.removed, ())


if __name__ == "__main__":
    unittest.main()
