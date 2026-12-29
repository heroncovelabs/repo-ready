import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_160 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    ModeChange,
    ModeViolation,
    RenamePair,
    build_index,
    check_modes,
    diff_indexes,
    index_from_records,
    index_sha256,
    parse_index,
    render_index,
)

H1 = hashlib.sha256(b"one").hexdigest()
H2 = hashlib.sha256(b"two").hexdigest()
H3 = hashlib.sha256(b"three").hexdigest()
EMPTY = hashlib.sha256(b"").hexdigest()


def entry(path: str, sha: str = H1, size: int = 3, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


def index_of(*entries: FileEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        e = entry("a/b.txt")
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a/b.txt", H1, 3, 0o644))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            e.path = "other"  # type: ignore[misc]

    def test_boundary_size_and_mode_accepted(self) -> None:
        self.assertEqual(entry("x", size=0, mode=0).mode, 0)
        self.assertEqual(entry("x", size=2**63 - 1, mode=0o777).size, 2**63 - 1)

    def test_size_above_bound_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", size=2**63)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", size=-1)

    def test_mode_above_bound_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", mode=0o1000)

    def test_negative_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", mode=-1)

    def test_bool_size_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            entry("x", size=True)

    def test_float_mode_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            entry("x", mode=420.0)

    def test_huge_int_size_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", size=10**30)

    def test_huge_int_mode_is_value_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", mode=10**400)

    def test_uppercase_sha256_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", sha=H1.upper())

    def test_short_sha256_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", sha=H1[:-1])

    def test_non_hex_sha256_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("x", sha="g" * 64)

    def test_bytes_sha256_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            entry("x", sha=H1.encode())  # type: ignore[arg-type]

    def test_list_path_is_type_error_before_any_comparison(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path=["a"], sha256=H1, size=1, mode=0o644)  # type: ignore[arg-type]

    def test_none_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path=None, sha256=H1, size=1, mode=0o644)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("/etc/passwd")

    def test_dot_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("./a")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\\b")

    def test_newline_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\nb")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\x00b")

    def test_del_character_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\x7fb")

    def test_unpaired_surrogate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("caf\udce9")

    def test_unicode_and_spaces_in_path_accepted(self) -> None:
        self.assertEqual(entry("docs/naïve file.md").path, "docs/naïve file.md")


class TestDigestIndexConstruction(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(len(DigestIndex()), 0)
        self.assertEqual(DigestIndex.from_entries([]), DigestIndex(()))

    def test_from_entries_sorts_by_path(self) -> None:
        idx = DigestIndex.from_entries([entry("b"), entry("a"), entry("a/z")])
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_from_entries_rejects_duplicate_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries([entry("a"), entry("a", sha=H2)])

    def test_direct_construction_requires_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]

    def test_direct_construction_requires_sorted_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))

    def test_direct_construction_rejects_duplicates(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a")))

    def test_direct_construction_rejects_non_entry_items(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a", H1, 1, 0o644),))  # type: ignore[arg-type]

    def test_from_entries_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries("abc")  # type: ignore[arg-type]

    def test_from_entries_rejects_mapping_input(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries({"a": entry("a")})  # type: ignore[arg-type]

    def test_from_entries_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries(None)  # type: ignore[arg-type]

    def test_from_entries_rejects_dict_record_as_item(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex.from_entries([{"path": "a"}])  # type: ignore[list-item]

    def test_get_and_paths(self) -> None:
        idx = index_of(entry("a"), entry("b"))
        self.assertEqual(idx.get("b"), entry("b"))
        self.assertIsNone(idx.get("c"))
        with self.assertRaises(TypeError):
            idx.get(["a"])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            idx.get("../a")


class TestIndexFromRecords(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_mappings_and_entries_mix(self) -> None:
        idx = index_from_records(
            [
                {"path": "z.txt", "sha256": H2, "size": 3, "mode": 0o755},
                entry("a.txt"),
            ]
        )
        self.assertEqual(idx.paths(), ("a.txt", "z.txt"))
        self.assertEqual(idx.get("z.txt").mode, 0o755)  # type: ignore[union-attr]

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([{"path": "a", "sha256": H1, "size": 1}])

    def test_extra_key_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([{"path": "a", "sha256": H1, "size": 1, "mode": 0o644, "owner": "x"}])

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([{1: "a", "sha256": H1, "size": 1, "mode": 0o644}])

    def test_wrong_record_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records([("a", H1, 1, 0o644)])  # type: ignore[list-item]

    def test_record_with_list_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records([{"path": ["a"], "sha256": H1, "size": 1, "mode": 0o644}])

    def test_record_with_bool_mode_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records([{"path": "a", "sha256": H1, "size": 1, "mode": True}])

    def test_duplicate_records_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([entry("a"), entry("a", sha=H2)])

    def test_records_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records("abc")  # type: ignore[arg-type]

    def test_none_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records(None)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int | None = None) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if mode is not None:
            os.chmod(target, mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"two", 0o600)
        self.write("a/one.txt", b"one", 0o755)
        idx = build_index(self.root)
        self.assertEqual(idx.paths(), ("a/one.txt", "b.txt"))
        self.assertEqual(idx.get("a/one.txt"), FileEntry("a/one.txt", H1, 3, 0o755))
        self.assertEqual(idx.get("b.txt"), FileEntry("b.txt", H2, 3, 0o600))

    def test_is_deterministic(self) -> None:
        for name in ("c", "a", "b/d", "b/c"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))
        self.assertEqual(index_sha256(build_index(self.root)), index_sha256(build_index(self.root)))

    def test_empty_file_digest(self) -> None:
        self.write("empty", b"", 0o644)
        self.assertEqual(build_index(self.root).get("empty"), FileEntry("empty", EMPTY, 0, 0o644))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 20) + 7)
        self.write("big.bin", data)
        entry_big = build_index(self.root).get("big.bin")
        assert entry_big is not None
        self.assertEqual(entry_big.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(entry_big.size, len(data))

    def test_ignore_file_glob(self) -> None:
        self.write("keep.py", b"one")
        self.write("skip.pyc", b"two")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("keep.py",))

    def test_ignore_basename_matches_at_any_depth(self) -> None:
        self.write("a/b/.DS_Store", b"one")
        self.write("a/keep", b"two")
        self.assertEqual(build_index(self.root, ignore=[".DS_Store"]).paths(), ("a/keep",))

    def test_ignore_directory_prunes_contents(self) -> None:
        self.write("build/out/x.bin", b"one")
        self.write("src/x.py", b"two")
        self.assertEqual(build_index(self.root, ignore=["build"]).paths(), ("src/x.py",))

    def test_ignore_directory_with_trailing_slash(self) -> None:
        self.write("build/x.bin", b"one")
        self.assertEqual(build_index(self.root, ignore=["build/"]).paths(), ())

    def test_ignore_anchored_path(self) -> None:
        self.write("docs/a.md", b"one")
        self.write("src/docs/b.md", b"two")
        self.assertEqual(build_index(self.root, ignore=["docs/*.md"]).paths(), ("src/docs/b.md",))

    def test_ignore_double_star_prefix(self) -> None:
        self.write("x/y/z/gen.py", b"one")
        self.write("gen.py", b"two")
        self.write("keep.py", b"three")
        self.assertEqual(build_index(self.root, ignore=["**/gen.py"]).paths(), ("keep.py",))

    def test_ignore_double_star_suffix(self) -> None:
        self.write("cache/a/b.txt", b"one")
        self.write("cachex/b.txt", b"two")
        self.assertEqual(build_index(self.root, ignore=["cache/**"]).paths(), ("cachex/b.txt",))

    def test_ignore_question_mark_does_not_cross_slash(self) -> None:
        self.write("axb.txt", b"one")
        self.write("ab.txt", b"two")
        self.write("axb/c.txt", b"three")
        self.write("a/b/c.txt", b"four")
        self.assertEqual(
            build_index(self.root, ignore=["a?b.txt", "a?b/c.txt"]).paths(),
            ("a/b/c.txt", "ab.txt"),
        )

    def test_ignore_star_does_not_cross_slash(self) -> None:
        self.write("a/b/c.txt", b"one")
        self.write("top.txt", b"two")
        self.assertEqual(build_index(self.root, ignore=["a/*.txt"]).paths(), ("a/b/c.txt", "top.txt"))

    def test_ignore_brackets_are_literal(self) -> None:
        self.write("f[1].txt", b"one")
        self.write("f1.txt", b"two")
        self.assertEqual(build_index(self.root, ignore=["f[1].txt"]).paths(), ("f1.txt",))

    def test_ignore_accepts_tuple_and_empty(self) -> None:
        self.write("a", b"one")
        self.assertEqual(build_index(self.root, ignore=()).paths(), ("a",))
        self.assertEqual(build_index(self.root, ignore=None).paths(), ("a",))

    def test_symlinks_are_not_indexed(self) -> None:
        self.write("real.txt", b"one")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_root_as_str_and_path_agree(self) -> None:
        self.write("a", b"one")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        self.write("a", b"one")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "a")

    def test_bytes_root_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(os.fsencode(str(self.root)))  # type: ignore[arg-type]

    def test_int_root_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(3)  # type: ignore[arg-type]

    def test_ignore_string_is_type_error(self) -> None:
        self.write("a", b"one")
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_non_string_item_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[["*.pyc"]])  # type: ignore[list-item]

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_slash_only_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/"])

    def test_ignore_pattern_with_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\nb"])

    def test_ignore_pattern_with_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\\b"])

    def test_ignore_validation_runs_even_when_tree_is_empty(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]


class TestRenderAndParse(unittest.TestCase):
    def test_empty_index_renders_empty_text(self) -> None:
        self.assertEqual(render_index(DigestIndex()), "")
        self.assertEqual(parse_index(""), DigestIndex())

    def test_render_format(self) -> None:
        idx = index_of(entry("a b.txt", H1, 3, 0o644), entry("z", H2, 0, 0o755))
        self.assertEqual(render_index(idx), f"{H1} 0644 3 a b.txt\n{H2} 0755 0 z\n")

    def test_round_trip(self) -> None:
        idx = index_of(entry("a/b", H1, 2**63 - 1, 0o777), entry("c", EMPTY, 0, 0))
        self.assertEqual(parse_index(render_index(idx)), idx)

    def test_index_sha256_is_digest_of_text(self) -> None:
        idx = index_of(entry("a"))
        self.assertEqual(index_sha256(idx), hashlib.sha256(render_index(idx).encode()).hexdigest())

    def test_index_sha256_of_empty_index(self) -> None:
        self.assertEqual(index_sha256(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_render_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            render_index([entry("a")])  # type: ignore[arg-type]

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 3 a")

    def test_parse_rejects_wrong_field_count(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 3\n")

    def test_parse_rejects_bad_mode_text(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 644 3 a\n")

    def test_parse_rejects_mode_above_777(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 1000 3 a\n")

    def test_parse_rejects_signed_or_padded_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 +3 a\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 03 a\n")

    def test_parse_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1.upper()} 0644 3 a\n")

    def test_parse_rejects_unsorted_lines(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 3 b\n{H1} 0644 3 a\n")

    def test_parse_rejects_duplicate_lines(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 3 a\n{H1} 0644 3 a\n")

    def test_parse_rejects_blank_line(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index("\n")

    def test_parse_rejects_carriage_return_inside_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H1} 0644 3 a\rb\n")

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_index(None)  # type: ignore[arg-type]


class TestCheckModes(unittest.TestCase):
    def test_default_allowed_modes(self) -> None:
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))

    def test_reports_disallowed_modes_sorted(self) -> None:
        idx = index_of(entry("a", mode=0o600), entry("b", mode=0o644), entry("c", mode=0o777))
        self.assertEqual(
            check_modes(idx),
            (ModeViolation("a", 0o600), ModeViolation("c", 0o777)),
        )

    def test_custom_allowed_modes(self) -> None:
        idx = index_of(entry("a", mode=0o600), entry("b", mode=0o644))
        self.assertEqual(check_modes(idx, allowed={0o600}), (ModeViolation("b", 0o644),))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(check_modes(DigestIndex()), ())

    def test_empty_allowed_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(index_of(entry("a")), allowed=[])

    def test_allowed_bool_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_modes(index_of(entry("a")), allowed=[True])  # type: ignore[list-item]

    def test_allowed_out_of_range_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(index_of(entry("a")), allowed=[0o1000])

    def test_allowed_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_modes(index_of(entry("a")), allowed="644")  # type: ignore[arg-type]

    def test_non_index_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_modes(None, allowed=[0o644])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = index_of(entry("a"), entry("b"))
        diff = diff_indexes(idx, idx)
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.is_clean)

    def test_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        old = index_of(entry("gone", H1))
        new = index_of(entry("new", H2))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        diff = diff_indexes(index_of(entry("a", H1)), index_of(entry("a", H2)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(index_of(entry("a", mode=0o644)), index_of(entry("a", mode=0o755)))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))

    def test_content_and_mode_change_reported_separately(self) -> None:
        diff = diff_indexes(index_of(entry("a", H1, mode=0o644)), index_of(entry("a", H2, mode=0o600)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_pairs_identical_content(self) -> None:
        old = index_of(entry("old/name.txt", H1))
        new = index_of(entry("new/name.txt", H1))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", H1, 0o644),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled(self) -> None:
        old = index_of(entry("x", H1))
        new = index_of(entry("y", H1))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff.removed, ("x",))

    def test_rename_requires_same_mode(self) -> None:
        old = index_of(entry("x", H1, mode=0o644))
        new = index_of(entry("y", H1, mode=0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff.removed, ("x",))

    def test_duplicate_content_pairs_first_with_first(self) -> None:
        old = index_of(entry("a1", H1), entry("a2", H1), entry("a3", H1))
        new = index_of(entry("b1", H1), entry("b2", H1))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a1", "b1", H1, 0o644), RenamePair("a2", "b2", H1, 0o644)),
        )
        self.assertEqual(diff.removed, ("a3",))
        self.assertEqual(diff.added, ())

    def test_rename_sorted_by_old_path(self) -> None:
        old = index_of(entry("b", H2), entry("a", H1))
        new = index_of(entry("y", H1), entry("x", H2))
        diff = diff_indexes(old, new)
        self.assertEqual([r.old_path for r in diff.renamed], ["a", "b"])

    def test_rename_plus_modification_of_same_content_is_not_a_rename(self) -> None:
        old = index_of(entry("a", H1))
        new = index_of(entry("a", H2), entry("b", H1))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.renamed, ())

    def test_result_tuples_are_sorted(self) -> None:
        old = index_of(entry("m", H1), entry("q", H2))
        new = index_of(entry("c", H3), entry("z", H3))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, tuple(sorted(diff.added)))
        self.assertEqual(diff.removed, tuple(sorted(diff.removed)))

    def test_diff_is_deterministic(self) -> None:
        old = index_of(entry("a", H1), entry("b", H2))
        new = index_of(entry("c", H1), entry("d", H3))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_detect_renames_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)  # type: ignore[arg-type]

    def test_non_index_arguments_are_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), {})  # type: ignore[arg-type]


class TestBuildAndDiffEndToEnd(unittest.TestCase):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"payload")
            (root / "tool.sh").write_bytes(b"run")
            os.chmod(root / "tool.sh", 0o644)
            before = build_index(root)
            (root / "a.txt").rename(root / "moved.txt")
            os.chmod(root / "tool.sh", 0o755)
            after = build_index(root)
        diff = diff_indexes(before, after)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("a.txt", "moved.txt")])
        self.assertEqual(diff.mode_changed, (ModeChange("tool.sh", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())


if __name__ == "__main__":
    unittest.main()
