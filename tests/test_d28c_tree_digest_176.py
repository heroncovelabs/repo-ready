import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_176 import (
    DirectoryManifest,
    ManifestDiff,
    ManifestEntry,
    SymlinkError,
    TreeDigestError,
    build_manifest,
    diff_manifests,
)

HEX_A = "a" * 64
HEX_B = "b" * 64


def write(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def entry(path: str, sha: str = HEX_A, size: int = 1) -> ManifestEntry:
    return ManifestEntry(path=path, sha256=sha, size=size)


class TreeDigestTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()


class TestBuildManifestHappyPath(TreeDigestTestBase):
    def test_single_file_entry_matches_sha256_and_size(self) -> None:
        write(self.root, "a.txt", b"hello")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (ManifestEntry("a.txt", hashlib.sha256(b"hello").hexdigest(), 5),),
        )

    def test_digest_is_sha256_over_canonical_serialisation(self) -> None:
        write(self.root, "a.txt", b"x")
        write(self.root, "d/b.txt", b"yy")
        manifest = build_manifest(self.root)
        sha_a = hashlib.sha256(b"x").hexdigest()
        sha_b = hashlib.sha256(b"yy").hexdigest()
        expected = hashlib.sha256(
            f"a.txt\x00{sha_a}\x001\nd/b.txt\x00{sha_b}\x002\n".encode("utf-8")
        ).hexdigest()
        self.assertEqual(manifest.digest, expected)

    def test_entries_are_sorted_by_path(self) -> None:
        for name in ["z.txt", "a/b.txt", "m.txt", "a.txt", "B.txt"]:
            write(self.root, name, b"1")
        self.assertEqual(
            build_manifest(self.root).paths(),
            ("B.txt", "a.txt", "a/b.txt", "m.txt", "z.txt"),
        )

    def test_digest_is_independent_of_creation_order(self) -> None:
        write(self.root, "one", b"1")
        write(self.root, "two", b"2")
        first = build_manifest(self.root).digest
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        write(other, "two", b"2")
        write(other, "one", b"1")
        self.assertEqual(build_manifest(other).digest, first)

    def test_content_change_changes_digest(self) -> None:
        write(self.root, "f", b"one")
        before = build_manifest(self.root).digest
        write(self.root, "f", b"two")
        self.assertNotEqual(build_manifest(self.root).digest, before)

    def test_rename_changes_digest(self) -> None:
        write(self.root, "f", b"same")
        before = build_manifest(self.root).digest
        (self.root / "f").rename(self.root / "g")
        self.assertNotEqual(build_manifest(self.root).digest, before)

    def test_path_like_root_is_accepted(self) -> None:
        write(self.root, "f", b"data")
        self.assertEqual(build_manifest(self.root), build_manifest(str(self.root)))

    def test_nested_directories_are_walked(self) -> None:
        write(self.root, "a/b/c/deep.txt", b"deep")
        self.assertEqual(build_manifest(self.root).paths(), ("a/b/c/deep.txt",))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"0123456789" * (1 << 14)
        write(self.root, "big", data)
        entry_big = build_manifest(self.root).entries[0]
        self.assertEqual(entry_big.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(entry_big.size, len(data))


class TestBuildManifestEdgeCases(TreeDigestTestBase):
    def test_empty_directory_gives_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, hashlib.sha256(b"").hexdigest())

    def test_empty_file_has_zero_size(self) -> None:
        write(self.root, "empty", b"")
        entry_empty = build_manifest(self.root).entries[0]
        self.assertEqual(entry_empty.size, 0)
        self.assertEqual(entry_empty.sha256, hashlib.sha256(b"").hexdigest())

    def test_empty_directories_are_not_entries(self) -> None:
        (self.root / "sub").mkdir()
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_exclude_none_equals_empty_exclude(self) -> None:
        write(self.root, "f", b"1")
        self.assertEqual(build_manifest(self.root, None), build_manifest(self.root, []))

    def test_exclude_tuple_is_accepted(self) -> None:
        write(self.root, "keep.txt", b"1")
        write(self.root, "skip.log", b"2")
        self.assertEqual(build_manifest(self.root, ("*.log",)).paths(), ("keep.txt",))

    def test_exclude_glob_removes_matching_files(self) -> None:
        write(self.root, "keep.txt", b"1")
        write(self.root, "skip.log", b"2")
        self.assertEqual(build_manifest(self.root, ["*.log"]).paths(), ("keep.txt",))

    def test_exclude_pattern_matches_relative_path(self) -> None:
        write(self.root, "src/a.py", b"1")
        write(self.root, "docs/a.py", b"2")
        self.assertEqual(build_manifest(self.root, ["docs/*"]).paths(), ("src/a.py",))

    def test_excluded_directory_is_pruned(self) -> None:
        write(self.root, "build/out/x.bin", b"1")
        write(self.root, "keep", b"2")
        self.assertEqual(build_manifest(self.root, ["build"]).paths(), ("keep",))

    def test_exclude_pattern_that_matches_nothing_is_harmless(self) -> None:
        write(self.root, "f", b"1")
        self.assertEqual(build_manifest(self.root, ["nomatch*"]).paths(), ("f",))

    def test_exclude_is_case_sensitive(self) -> None:
        write(self.root, "README.md", b"1")
        self.assertEqual(build_manifest(self.root, ["*.MD"]).paths(), ("README.md",))

    def test_excluding_everything_gives_empty_manifest(self) -> None:
        write(self.root, "a", b"1")
        self.assertEqual(build_manifest(self.root, ["*"]).entries, ())

    def test_unicode_file_name_is_accepted(self) -> None:
        write(self.root, "naïve/データ.txt", b"1")
        self.assertEqual(build_manifest(self.root).paths(), ("naïve/データ.txt",))

    def test_root_with_trailing_separator_is_accepted(self) -> None:
        write(self.root, "f", b"1")
        self.assertEqual(build_manifest(str(self.root) + os.sep).paths(), ("f",))


class TestBuildManifestErrors(TreeDigestTestBase):
    def test_root_wrong_type_raises_type_error(self) -> None:
        for bad in [None, 3, ["x"], b"bytes-root"]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_manifest(bad)

    def test_empty_root_string_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("")

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "missing")

    def test_root_that_is_a_file_is_rejected(self) -> None:
        write(self.root, "f", b"1")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "f")

    def test_exclude_wrong_container_type_raises_type_error(self) -> None:
        for bad in ["*.log", {"*.log"}, 5, {"a": 1}]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_manifest(self.root, bad)

    def test_exclude_non_string_item_raises_type_error(self) -> None:
        for bad in [[1], [["*.log"]], [None]]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_manifest(self.root, bad)

    def test_exclude_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, [""])

    def test_exclude_pattern_with_control_char_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, ["a\nb"])

    def test_file_symlink_is_rejected(self) -> None:
        write(self.root, "real", b"1")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_directory_symlink_is_rejected_without_descending(self) -> None:
        write(self.root, "real/x", b"1")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        os.symlink(self.root / "nowhere", self.root / "dangling")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_symlink_root_is_rejected(self) -> None:
        real = Path(self._tmp.name) / "real"
        real.mkdir()
        link = Path(self._tmp.name) / "link"
        os.symlink(real, link)
        with self.assertRaises(SymlinkError):
            build_manifest(link)

    def test_symlink_error_is_tree_digest_error(self) -> None:
        self.assertTrue(issubclass(SymlinkError, TreeDigestError))
        self.assertTrue(issubclass(TreeDigestError, ValueError))

    def test_symlink_inside_excluded_directory_is_not_inspected(self) -> None:
        (self.root / "skip").mkdir()
        os.symlink(self.root / "nowhere", self.root / "skip" / "dangling")
        self.assertEqual(build_manifest(self.root, ["skip"]).entries, ())

    def test_fifo_is_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_name_with_newline_is_rejected(self) -> None:
        write(self.root, "bad\nname", b"1")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)


class TestManifestEntryValidation(unittest.TestCase):
    def test_valid_entry_is_constructed(self) -> None:
        self.assertEqual(entry("dir/file.txt", HEX_B, 0).sha256, HEX_B)

    def test_path_must_be_str(self) -> None:
        for bad in [None, b"a", 1, ["a"]]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ManifestEntry(path=bad, sha256=HEX_A, size=1)

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("")

    def test_path_must_be_relative(self) -> None:
        for bad in ["/abs", "C:/x", "back\\slash"]:
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                entry(bad)

    def test_path_must_not_have_dot_or_empty_components(self) -> None:
        for bad in ["a//b", "a/./b", "a/../b", "./a", "a/", ".."]:
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                entry(bad)

    def test_path_must_not_contain_control_characters(self) -> None:
        for bad in ["a\x00b", "a\tb", "a\x7fb"]:
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                entry(bad)

    def test_path_must_be_encodable_utf8(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("bad\ud800name")

    def test_sha256_must_be_str(self) -> None:
        for bad in [None, bytes.fromhex(HEX_A), 0]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ManifestEntry(path="a", sha256=bad, size=1)

    def test_sha256_must_be_64_lowercase_hex(self) -> None:
        for bad in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 63 + "\n"]:
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path="a", sha256=bad, size=1)

    def test_size_must_be_int_not_bool_or_float(self) -> None:
        for bad in [None, "1", 1.0, True, False]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ManifestEntry(path="a", sha256=HEX_A, size=bad)

    def test_size_must_be_non_negative(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(path="a", sha256=HEX_A, size=-1)

    def test_size_accepts_boundary_zero_and_huge_int(self) -> None:
        self.assertEqual(ManifestEntry(path="a", sha256=HEX_A, size=0).size, 0)
        huge = 10**30
        self.assertEqual(ManifestEntry(path="a", sha256=HEX_A, size=huge).size, huge)

    def test_entry_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").size = 2  # type: ignore[misc]


class TestDirectoryManifestValidation(unittest.TestCase):
    def test_empty_manifest_digest_is_sha256_of_empty(self) -> None:
        self.assertEqual(DirectoryManifest().digest, hashlib.sha256(b"").hexdigest())

    def test_entries_must_be_tuple(self) -> None:
        for bad in [[entry("a")], None, "a", {entry("a")}]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                DirectoryManifest(entries=bad)  # type: ignore[arg-type]

    def test_every_entry_must_be_manifest_entry(self) -> None:
        for bad in [("a",), (None,), ({"path": "a"},), ([entry("a")],)]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                DirectoryManifest(entries=bad)  # type: ignore[arg-type]

    def test_entries_must_be_sorted(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(entry("b"), entry("a")))

    def test_entries_must_be_unique(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(entry("a"), entry("a", HEX_B)))

    def test_paths_helper_returns_sorted_paths(self) -> None:
        self.assertEqual(DirectoryManifest(entries=(entry("a"), entry("b"))).paths(), ("a", "b"))

    def test_digest_is_not_part_of_equality(self) -> None:
        self.assertEqual(DirectoryManifest(entries=(entry("a"),)), DirectoryManifest(entries=(entry("a"),)))

    def test_manifest_is_frozen(self) -> None:
        manifest = DirectoryManifest()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            manifest.entries = ()  # type: ignore[misc]


class TestDiffManifests(unittest.TestCase):
    def test_identical_manifests_give_empty_diff(self) -> None:
        manifest = DirectoryManifest(entries=(entry("a"),))
        result = diff_manifests(manifest, manifest)
        self.assertEqual(result, ManifestDiff())
        self.assertTrue(result.is_empty)

    def test_added_path_is_reported(self) -> None:
        old = DirectoryManifest()
        new = DirectoryManifest(entries=(entry("a"),))
        self.assertEqual(diff_manifests(old, new).added, ("a",))

    def test_removed_path_is_reported(self) -> None:
        old = DirectoryManifest(entries=(entry("a"),))
        new = DirectoryManifest()
        self.assertEqual(diff_manifests(old, new).removed, ("a",))

    def test_sha_change_is_reported_as_changed(self) -> None:
        old = DirectoryManifest(entries=(entry("a", HEX_A),))
        new = DirectoryManifest(entries=(entry("a", HEX_B),))
        self.assertEqual(diff_manifests(old, new).changed, ("a",))

    def test_size_change_alone_is_reported_as_changed(self) -> None:
        old = DirectoryManifest(entries=(entry("a", HEX_A, 1),))
        new = DirectoryManifest(entries=(entry("a", HEX_A, 2),))
        self.assertEqual(diff_manifests(old, new).changed, ("a",))

    def test_diff_results_are_sorted_and_separated(self) -> None:
        old = DirectoryManifest(entries=(entry("b"), entry("c"), entry("d", HEX_A)))
        new = DirectoryManifest(entries=(entry("a"), entry("c", HEX_B), entry("d", HEX_A), entry("e")))
        result = diff_manifests(old, new)
        self.assertEqual(result.added, ("a", "e"))
        self.assertEqual(result.removed, ("b",))
        self.assertEqual(result.changed, ("c",))
        self.assertFalse(result.is_empty)

    def test_diff_is_symmetric_for_added_and_removed(self) -> None:
        old = DirectoryManifest(entries=(entry("a"),))
        new = DirectoryManifest()
        forward = diff_manifests(old, new)
        backward = diff_manifests(new, old)
        self.assertEqual(forward.removed, backward.added)
        self.assertEqual(forward.added, backward.removed)

    def test_diff_of_real_trees_detects_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "f", b"one")
            before = build_manifest(root)
            write(root, "f", b"two")
            after = build_manifest(root)
        self.assertEqual(diff_manifests(before, after).changed, ("f",))

    def test_diff_rejects_non_manifest_arguments(self) -> None:
        manifest = DirectoryManifest()
        for bad in [None, {}, [], "x"]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    diff_manifests(bad, manifest)
                with self.assertRaises(TypeError):
                    diff_manifests(manifest, bad)

    def test_diff_is_a_frozen_dataclass(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ManifestDiff().added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
