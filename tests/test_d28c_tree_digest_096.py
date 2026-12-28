import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_096 import (
    DirectoryManifest,
    ManifestDiff,
    ManifestEntry,
    SymlinkError,
    TreeDigestError,
    build_manifest,
    compare_manifests,
)

H_A = hashlib.sha256(b"a").hexdigest()
H_B = hashlib.sha256(b"b").hexdigest()
H_C = hashlib.sha256(b"c").hexdigest()


def entry(path: str, sha: str = H_A, size: int = 1) -> ManifestEntry:
    return ManifestEntry(path=path, sha256=sha, size=size)


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes = b"x") -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


class TestEntryValidation(unittest.TestCase):
    def test_valid_entry_round_trips(self) -> None:
        e = entry("dir/file.txt", H_B, 5)
        self.assertEqual((e.path, e.sha256, e.size), ("dir/file.txt", H_B, 5))

    def test_zero_size_is_allowed(self) -> None:
        self.assertEqual(entry("empty", size=0).size, 0)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ManifestEntry(path=b"a", sha256=H_A, size=1)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("")

    def test_path_must_not_contain_nul(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("a\x00b")

    def test_path_must_not_be_absolute(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("/etc/passwd")

    def test_path_must_not_use_backslashes(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("a\\b")

    def test_path_must_not_have_dot_components(self) -> None:
        for bad in ("a/../b", "./a", "a//b", "a/.", "a/"):
            with self.subTest(path=bad), self.assertRaises(TreeDigestError):
                entry(bad)

    def test_sha_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ManifestEntry(path="a", sha256=["x"], size=1)  # type: ignore[arg-type]

    def test_sha_must_be_64_lowercase_hex(self) -> None:
        for bad in ("", "abc", H_A.upper(), H_A[:-1] + "g", H_A + "0"):
            with self.subTest(sha=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path="a", sha256=bad, size=1)

    def test_size_must_be_int_not_bool_or_float(self) -> None:
        for bad in (1.0, "1", True, None):
            with self.subTest(size=bad), self.assertRaises(TypeError):
                ManifestEntry(path="a", sha256=H_A, size=bad)  # type: ignore[arg-type]

    def test_size_must_not_be_negative(self) -> None:
        with self.assertRaises(TreeDigestError):
            entry("a", size=-1)

    def test_huge_size_is_accepted_without_overflow(self) -> None:
        self.assertEqual(entry("a", size=10**30).size, 10**30)


class TestManifestValidation(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        m = DirectoryManifest()
        self.assertEqual(m.entries, ())
        self.assertEqual(m.paths(), ())

    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DirectoryManifest(entries=[entry("a")])  # type: ignore[arg-type]

    def test_entries_must_hold_manifest_entries(self) -> None:
        with self.assertRaises(TypeError):
            DirectoryManifest(entries=(("a", H_A, 1),))  # type: ignore[arg-type]

    def test_unhashable_nested_value_is_type_error_not_crash(self) -> None:
        with self.assertRaises(TypeError):
            DirectoryManifest(entries=([["nested"]],))  # type: ignore[arg-type]

    def test_entries_must_be_sorted(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(entry("b"), entry("a")))

    def test_entries_must_be_unique(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(entry("a"), entry("a")))

    def test_paths_helper(self) -> None:
        self.assertEqual(DirectoryManifest(entries=(entry("a"), entry("b/c"))).paths(), ("a", "b/c"))


class TestDigest(unittest.TestCase):
    def test_empty_digest_is_sha256_of_empty_input(self) -> None:
        self.assertEqual(DirectoryManifest().digest, hashlib.sha256(b"").hexdigest())

    def test_digest_matches_canonical_encoding(self) -> None:
        m = DirectoryManifest(entries=(entry("a", H_A, 1), entry("b", H_B, 2)))
        expected = hashlib.sha256(
            f"a\x00{H_A}\x001\nb\x00{H_B}\x002\n".encode("utf-8")
        ).hexdigest()
        self.assertEqual(m.digest, expected)

    def test_digest_is_deterministic(self) -> None:
        a = DirectoryManifest(entries=(entry("a"), entry("b", H_B)))
        b = DirectoryManifest(entries=(entry("a"), entry("b", H_B)))
        self.assertEqual(a.digest, b.digest)

    def test_digest_changes_when_content_changes(self) -> None:
        a = DirectoryManifest(entries=(entry("a", H_A),))
        b = DirectoryManifest(entries=(entry("a", H_B),))
        self.assertNotEqual(a.digest, b.digest)

    def test_digest_changes_when_size_changes(self) -> None:
        a = DirectoryManifest(entries=(entry("a", size=1),))
        b = DirectoryManifest(entries=(entry("a", size=2),))
        self.assertNotEqual(a.digest, b.digest)

    def test_digest_changes_when_path_changes(self) -> None:
        a = DirectoryManifest(entries=(entry("a"),))
        b = DirectoryManifest(entries=(entry("c"),))
        self.assertNotEqual(a.digest, b.digest)

    def test_path_and_separator_cannot_collide(self) -> None:
        # NUL separators keep "a" + sha-prefix ambiguity out of the encoding.
        a = DirectoryManifest(entries=(entry("ab", H_A, 1),))
        b = DirectoryManifest(entries=(entry("a", H_A, 1),))
        self.assertNotEqual(a.digest, b.digest)


class TestBuildManifestHappyPath(TreeTestCase):
    def test_empty_directory(self) -> None:
        m = build_manifest(self.root)
        self.assertEqual(m.entries, ())
        self.assertEqual(m.digest, DirectoryManifest().digest)

    def test_single_file(self) -> None:
        self.write("f.txt", b"hello")
        m = build_manifest(self.root)
        self.assertEqual(m.entries, (ManifestEntry("f.txt", hashlib.sha256(b"hello").hexdigest(), 5),))

    def test_nested_files_use_posix_relative_paths_sorted(self) -> None:
        self.write("z.txt")
        self.write("a/b/c.txt")
        self.write("a/a.txt")
        self.write("m.txt")
        self.assertEqual(build_manifest(self.root).paths(), ("a/a.txt", "a/b/c.txt", "m.txt", "z.txt"))

    def test_identical_trees_have_identical_digest(self) -> None:
        other = Path(self._tmp.name) / "other"
        (other / "sub").mkdir(parents=True)
        (other / "sub" / "x").write_bytes(b"x")
        self.write("sub/x")
        self.assertEqual(build_manifest(self.root).digest, build_manifest(other).digest)

    def test_content_change_is_reflected(self) -> None:
        self.write("f", b"one")
        before = build_manifest(self.root)
        self.write("f", b"two")
        after = build_manifest(self.root)
        self.assertNotEqual(before.digest, after.digest)

    def test_empty_file_has_zero_size(self) -> None:
        self.write("empty", b"")
        m = build_manifest(self.root)
        self.assertEqual(m.entries[0].size, 0)
        self.assertEqual(m.entries[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"0123456789" * 20000
        self.write("big", data)
        m = build_manifest(self.root)
        self.assertEqual(m.entries[0].size, len(data))
        self.assertEqual(m.entries[0].sha256, hashlib.sha256(data).hexdigest())

    def test_accepts_str_and_pathlike(self) -> None:
        self.write("f")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_empty_exclude_lists_are_no_ops(self) -> None:
        self.write("f")
        base = build_manifest(self.root)
        self.assertEqual(build_manifest(self.root, exclude=[]), base)
        self.assertEqual(build_manifest(self.root, exclude=()), base)
        self.assertEqual(build_manifest(self.root, exclude=None), base)


class TestExclusions(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py")
        self.write("build/out.o")
        self.write("src/mod.pyc")
        self.write("src/mod.py")
        self.write(".cache/x")

    def test_glob_on_file_name(self) -> None:
        self.assertIn("src/mod.py", build_manifest(self.root, exclude=["*.pyc"]).paths())
        self.assertNotIn("src/mod.pyc", build_manifest(self.root, exclude=["*.pyc"]).paths())

    def test_glob_matches_full_relative_path(self) -> None:
        paths = build_manifest(self.root, exclude=["src/*.pyc"]).paths()
        self.assertNotIn("src/mod.pyc", paths)
        self.assertIn("keep.py", paths)

    def test_directory_pattern_prunes_subtree(self) -> None:
        paths = build_manifest(self.root, exclude=["build"]).paths()
        self.assertNotIn("build/out.o", paths)
        self.assertIn("keep.py", paths)

    def test_star_crosses_directory_separators(self) -> None:
        self.assertNotIn("build/out.o", build_manifest(self.root, exclude=["build/*"]).paths())

    def test_multiple_patterns_and_duplicates(self) -> None:
        paths = build_manifest(self.root, exclude=["*.pyc", "*.pyc", "build"]).paths()
        self.assertEqual(paths, (".cache/x", "keep.py", "src/mod.py"))

    def test_pattern_matching_nothing_excludes_nothing(self) -> None:
        self.assertEqual(
            build_manifest(self.root, exclude=["nomatch*"]).paths(),
            build_manifest(self.root).paths(),
        )

    def test_exclusion_changes_digest(self) -> None:
        self.assertNotEqual(
            build_manifest(self.root).digest,
            build_manifest(self.root, exclude=["*.pyc"]).digest,
        )

    def test_exclude_accepts_frozenset_and_set(self) -> None:
        self.assertEqual(
            build_manifest(self.root, exclude=frozenset({"build"})),
            build_manifest(self.root, exclude={"build"}),
        )

    def test_exclude_must_not_be_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="*.pyc")  # type: ignore[arg-type]

    def test_exclude_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=b"*.pyc")  # type: ignore[arg-type]

    def test_exclude_must_be_a_collection(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=42)  # type: ignore[arg-type]

    def test_exclude_items_must_be_str(self) -> None:
        for bad in (["*.py", 1], [None], [["nested"]], [b"x"]):
            with self.subTest(exclude=bad), self.assertRaises(TypeError):
                build_manifest(self.root, exclude=bad)  # type: ignore[arg-type]

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=[""])

    def test_absolute_or_backslash_pattern_is_rejected(self) -> None:
        for bad in ("/abs", "a\\b", "x\x00y"):
            with self.subTest(pattern=bad), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=[bad])


class TestSymlinkRejection(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("real.txt")
        self.outside = Path(self._tmp.name) / "outside"
        self.outside.mkdir()
        (self.outside / "secret").write_bytes(b"s")

    def test_symlink_to_file_is_rejected(self) -> None:
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_symlink_to_directory_is_rejected(self) -> None:
        os.symlink(self.outside, self.root / "linkdir")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root)

    def test_symlink_inside_excluded_directory_is_ignored(self) -> None:
        (self.root / "skip").mkdir()
        os.symlink(self.outside, self.root / "skip" / "l")
        m = build_manifest(self.root, exclude=["skip"])
        self.assertEqual(m.paths(), ("real.txt",))

    def test_excluded_symlinked_file_is_ignored(self) -> None:
        os.symlink(self.root / "real.txt", self.root / "x.lnk")
        self.assertEqual(build_manifest(self.root, exclude=["*.lnk"]).paths(), ("real.txt",))

    def test_non_excluded_symlink_rejected_even_with_exclusions(self) -> None:
        os.symlink(self.root / "real.txt", self.root / "x.link")
        with self.assertRaises(SymlinkError):
            build_manifest(self.root, exclude=["*.lnk"])

    def test_symlink_root_is_rejected(self) -> None:
        link = Path(self._tmp.name) / "rootlink"
        os.symlink(self.root, link)
        with self.assertRaises(SymlinkError):
            build_manifest(link)

    def test_symlink_error_is_a_tree_digest_error(self) -> None:
        self.assertTrue(issubclass(SymlinkError, TreeDigestError))


class TestBuildManifestInvalidInput(TreeTestCase):
    def test_root_must_be_str_or_pathlike(self) -> None:
        for bad in (None, 1, ["x"], b"bytes-path"):
            with self.subTest(root=bad), self.assertRaises(TypeError):
                build_manifest(bad)  # type: ignore[arg-type]

    def test_root_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("")

    def test_root_must_not_contain_nul(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("a\x00b")

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "nope")

    def test_file_root_is_rejected(self) -> None:
        self.write("f")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "f")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(TreeDigestError, ValueError))


class TestCompareManifests(unittest.TestCase):
    def test_identical_manifests_have_empty_diff(self) -> None:
        m = DirectoryManifest(entries=(entry("a"), entry("b")))
        diff = compare_manifests(m, m)
        self.assertEqual(diff, ManifestDiff())
        self.assertTrue(diff.is_empty)

    def test_both_empty(self) -> None:
        self.assertTrue(compare_manifests(DirectoryManifest(), DirectoryManifest()).is_empty)

    def test_added_paths(self) -> None:
        old = DirectoryManifest()
        new = DirectoryManifest(entries=(entry("a"), entry("b")))
        diff = compare_manifests(old, new)
        self.assertEqual(diff.added, ("a", "b"))
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_empty)

    def test_removed_paths(self) -> None:
        old = DirectoryManifest(entries=(entry("a"), entry("b")))
        diff = compare_manifests(old, DirectoryManifest())
        self.assertEqual(diff.removed, ("a", "b"))
        self.assertEqual(diff.added, ())

    def test_modified_by_hash(self) -> None:
        old = DirectoryManifest(entries=(entry("a", H_A),))
        new = DirectoryManifest(entries=(entry("a", H_B),))
        diff = compare_manifests(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added + diff.removed, ())

    def test_modified_by_size_only(self) -> None:
        old = DirectoryManifest(entries=(entry("a", H_A, 1),))
        new = DirectoryManifest(entries=(entry("a", H_A, 2),))
        self.assertEqual(compare_manifests(old, new).modified, ("a",))

    def test_mixed_changes_are_sorted(self) -> None:
        old = DirectoryManifest(entries=(entry("b", H_A), entry("c", H_A), entry("e", H_A)))
        new = DirectoryManifest(entries=(entry("a", H_A), entry("b", H_B), entry("d", H_A), entry("e", H_A)))
        diff = compare_manifests(old, new)
        self.assertEqual(diff.added, ("a", "d"))
        self.assertEqual(diff.removed, ("c",))
        self.assertEqual(diff.modified, ("b",))

    def test_diff_is_directional(self) -> None:
        old = DirectoryManifest(entries=(entry("a"),))
        new = DirectoryManifest()
        self.assertEqual(compare_manifests(old, new).removed, ("a",))
        self.assertEqual(compare_manifests(new, old).added, ("a",))

    def test_compare_real_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "x").write_bytes(b"1")
            before = build_manifest(root)
            (root / "x").write_bytes(b"2")
            (root / "y").write_bytes(b"3")
            after = build_manifest(root)
            diff = compare_manifests(before, after)
            self.assertEqual(diff.modified, ("x",))
            self.assertEqual(diff.added, ("y",))

    def test_compare_rejects_non_manifest(self) -> None:
        m = DirectoryManifest()
        for bad in (None, [], {}, "x"):
            with self.subTest(arg=bad), self.assertRaises(TypeError):
                compare_manifests(bad, m)  # type: ignore[arg-type]
            with self.subTest(arg=bad), self.assertRaises(TypeError):
                compare_manifests(m, bad)  # type: ignore[arg-type]


class TestManifestDiffDataclass(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        self.assertTrue(ManifestDiff().is_empty)

    def test_is_frozen(self) -> None:
        import dataclasses

        with self.assertRaises(dataclasses.FrozenInstanceError):
            ManifestDiff().added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
