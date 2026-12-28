import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_156 import (
    DirectoryManifest,
    FileDigest,
    ManifestDiff,
    TreeDigestError,
    build_manifest,
    diff_manifests,
    manifest_digest,
    render_manifest,
)

HEX_A = "a" * 64
HEX_B = "b" * 64


def write(root: Path, rel: str, data: bytes = b"x") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeDigestTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestBuildManifestHappyPath(TreeDigestTestCase):
    def test_digests_match_hashlib(self) -> None:
        write(self.root, "a.txt", b"hello")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, (FileDigest("a.txt", sha(b"hello"), 5),))

    def test_nested_files_use_posix_relative_paths(self) -> None:
        write(self.root, "pkg/sub/mod.py", b"print(1)")
        manifest = build_manifest(str(self.root))
        self.assertEqual([e.path for e in manifest], ["pkg/sub/mod.py"])

    def test_accepts_pathlike_and_str_equally(self) -> None:
        write(self.root, "a.txt")
        self.assertEqual(build_manifest(self.root), build_manifest(str(self.root)))

    def test_entries_sorted_by_path_regardless_of_creation_order(self) -> None:
        write(self.root, "z.txt")
        write(self.root, "a/b.txt")
        write(self.root, "a.txt")
        write(self.root, "a-b.txt")
        paths = [e.path for e in build_manifest(self.root)]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(paths, ["a-b.txt", "a.txt", "a/b.txt", "z.txt"])

    def test_deterministic_across_builds(self) -> None:
        write(self.root, "x/1.txt", b"1")
        write(self.root, "y/2.txt", b"2")
        first = build_manifest(self.root)
        second = build_manifest(self.root)
        self.assertEqual(first, second)
        self.assertEqual(manifest_digest(first), manifest_digest(second))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = os.urandom(200_000)
        write(self.root, "big.bin", data)
        entry = build_manifest(self.root).entries[0]
        self.assertEqual(entry.sha256, sha(data))
        self.assertEqual(entry.size, len(data))

    def test_empty_file_has_zero_size(self) -> None:
        write(self.root, "empty", b"")
        entry = build_manifest(self.root).entries[0]
        self.assertEqual((entry.size, entry.sha256), (0, sha(b"")))

    def test_empty_directory_gives_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(len(manifest), 0)
        self.assertEqual(render_manifest(manifest), "")
        self.assertEqual(manifest_digest(manifest), sha(b""))

    def test_directories_without_files_are_not_entries(self) -> None:
        (self.root / "empty_dir" / "deeper").mkdir(parents=True)
        self.assertEqual(len(build_manifest(self.root)), 0)

    def test_hidden_files_are_included(self) -> None:
        write(self.root, ".hidden")
        self.assertEqual([e.path for e in build_manifest(self.root)], [".hidden"])

    def test_content_change_changes_digest(self) -> None:
        write(self.root, "f", b"one")
        before = manifest_digest(build_manifest(self.root))
        write(self.root, "f", b"two")
        self.assertNotEqual(before, manifest_digest(build_manifest(self.root)))


class TestExclusions(TreeDigestTestCase):
    def setUp(self) -> None:
        super().setUp()
        write(self.root, "keep.py")
        write(self.root, "build/out.o")
        write(self.root, "build/deep/x.o")
        write(self.root, "src/mod.pyc")
        write(self.root, "src/mod.py")
        write(self.root, "a/b/cache.tmp")

    def paths(self, *patterns: str) -> list[str]:
        return [e.path for e in build_manifest(self.root, exclude=patterns)]

    def test_no_exclusions_keeps_everything(self) -> None:
        self.assertEqual(len(self.paths()), 6)

    def test_directory_name_excludes_subtree(self) -> None:
        self.assertNotIn("build/deep/x.o", self.paths("build"))

    def test_segment_glob_only_matches_at_its_level(self) -> None:
        self.assertIn("src/mod.pyc", self.paths("*.pyc"))
        self.assertNotIn("src/mod.pyc", self.paths("src/*.pyc"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertIn("a/b/cache.tmp", self.paths("*.tmp"))
        self.assertIn("a/b/cache.tmp", self.paths("a/*.tmp"))
        self.assertNotIn("a/b/cache.tmp", self.paths("a/*/*.tmp"))

    def test_double_star_matches_any_depth(self) -> None:
        self.assertNotIn("a/b/cache.tmp", self.paths("**/*.tmp"))
        self.assertNotIn("build/deep/x.o", self.paths("**/*.o"))

    def test_double_star_matches_zero_directories(self) -> None:
        self.assertNotIn("keep.py", self.paths("**/keep.py"))

    def test_question_mark_and_bracket_classes(self) -> None:
        self.assertNotIn("keep.py", self.paths("keep.p?"))
        self.assertNotIn("src/mod.py", self.paths("src/mod.[p]y"))

    def test_exact_file_pattern(self) -> None:
        self.assertNotIn("keep.py", self.paths("keep.py"))
        self.assertIn("src/mod.py", self.paths("keep.py"))

    def test_excluded_entries_are_not_read(self) -> None:
        os.chmod(self.root / "build" / "out.o", 0)
        try:
            self.assertNotIn("build/out.o", self.paths("build"))
        finally:
            os.chmod(self.root / "build" / "out.o", 0o644)

    def test_multiple_patterns_combine(self) -> None:
        self.assertEqual(
            sorted(self.paths("build", "**/*.pyc", "**/*.tmp")), ["keep.py", "src/mod.py"]
        )

    def test_empty_exclude_iterable_is_allowed(self) -> None:
        self.assertEqual(len(build_manifest(self.root, exclude=[])), 6)

    def test_generator_exclude_is_accepted(self) -> None:
        self.assertEqual(len(build_manifest(self.root, exclude=(p for p in ["build"]))), 4)


class TestSymlinkAndSpecialFiles(TreeDigestTestCase):
    def test_symlink_to_file_is_rejected(self) -> None:
        write(self.root, "real.txt")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symbolic links"):
            build_manifest(self.root)

    def test_symlink_to_directory_is_rejected(self) -> None:
        write(self.root, "real/x.txt")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(TreeDigestError, "link"):
            build_manifest(self.root)

    def test_symlink_inside_excluded_directory_is_not_inspected(self) -> None:
        write(self.root, "keep.txt")
        (self.root / "skip").mkdir()
        os.symlink(self.root, self.root / "skip" / "loop")
        manifest = build_manifest(self.root, exclude=["skip"])
        self.assertEqual([e.path for e in manifest], ["keep.txt"])

    def test_symlink_outside_excluded_directory_is_rejected(self) -> None:
        (self.root / "skip").mkdir()
        os.symlink(self.root, self.root / "loop")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["skip"])

    def test_root_symlink_is_rejected(self) -> None:
        link = Path(self._tmp.name) / "rootlink"
        os.symlink(self.root, link)
        with self.assertRaisesRegex(TreeDigestError, "symbolic links"):
            build_manifest(link)

    def test_fifo_is_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "special files"):
            build_manifest(self.root)


class TestRootValidation(TreeDigestTestCase):
    def test_missing_root_raises(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "does not exist"):
            build_manifest(self.root / "nope")

    def test_file_root_raises(self) -> None:
        write(self.root, "f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "f")

    def test_root_must_be_path_like(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(None)  # type: ignore[arg-type]

    def test_root_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(os.fsencode(str(self.root)))  # type: ignore[arg-type]

    def test_root_with_nul_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(str(self.root) + "\x00")

    def test_root_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(3)  # type: ignore[arg-type]


class TestExcludeValidation(TreeDigestTestCase):
    def test_none_exclude_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=None)  # type: ignore[arg-type]

    def test_single_string_exclude_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="build")  # type: ignore[arg-type]

    def test_non_iterable_exclude_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=5)  # type: ignore[arg-type]

    def test_non_str_pattern_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=[["build"]])  # type: ignore[list-item]

    def test_bytes_pattern_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=[b"build"])  # type: ignore[list-item]

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "empty"):
            build_manifest(self.root, exclude=[""])

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "relative"):
            build_manifest(self.root, exclude=["/build"])

    def test_empty_segment_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["build/"])

    def test_control_character_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["bu\nild"])


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = FileDigest("a/b.txt", HEX_A, 0)
        self.assertEqual(record.size, 0)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest(b"a", HEX_A, 1)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("", HEX_A, 1)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("/etc/passwd", HEX_A, 1)

    def test_backslash_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a\\b", HEX_A, 1)

    def test_dotdot_segment_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a/../b", HEX_A, 1)

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("./a", HEX_A, 1)

    def test_double_slash_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a//b", HEX_A, 1)

    def test_newline_in_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a\nb", HEX_A, 1)

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a\x00b", HEX_A, 1)

    def test_lone_surrogate_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a\udcffb", HEX_A, 1)

    def test_sha_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", bytes(32), 1)  # type: ignore[arg-type]

    def test_sha_wrong_length_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a", "a" * 63, 1)

    def test_sha_uppercase_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a", "A" * 64, 1)

    def test_sha_non_hex_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a", "g" * 64, 1)

    def test_size_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", HEX_A, 1.0)  # type: ignore[arg-type]

    def test_size_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", HEX_A, True)  # type: ignore[arg-type]

    def test_size_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", HEX_A, None)  # type: ignore[arg-type]

    def test_size_negative_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest("a", HEX_A, -1)

    def test_huge_size_accepted_without_overflow(self) -> None:
        self.assertEqual(FileDigest("a", HEX_A, 10**30).size, 10**30)


class TestDirectoryManifestValidation(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        manifest = DirectoryManifest()
        self.assertEqual(len(manifest), 0)
        self.assertEqual(list(manifest), [])

    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DirectoryManifest(entries=[FileDigest("a", HEX_A, 1)])  # type: ignore[arg-type]

    def test_entries_must_hold_file_digests(self) -> None:
        with self.assertRaises(TypeError):
            DirectoryManifest(entries=(("a", HEX_A, 1),))  # type: ignore[arg-type]

    def test_entries_must_be_sorted(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(FileDigest("b", HEX_A, 1), FileDigest("a", HEX_A, 1)))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest(entries=(FileDigest("a", HEX_A, 1), FileDigest("a", HEX_B, 1)))

    def test_get_returns_record_or_none(self) -> None:
        manifest = DirectoryManifest(entries=(FileDigest("a", HEX_A, 1),))
        self.assertEqual(manifest.get("a"), FileDigest("a", HEX_A, 1))
        self.assertIsNone(manifest.get("missing"))

    def test_get_validates_path(self) -> None:
        manifest = DirectoryManifest()
        with self.assertRaises(TreeDigestError):
            manifest.get("../x")

    def test_render_rejects_non_manifest(self) -> None:
        with self.assertRaises(TypeError):
            render_manifest([FileDigest("a", HEX_A, 1)])  # type: ignore[arg-type]

    def test_digest_rejects_non_manifest(self) -> None:
        with self.assertRaises(TypeError):
            manifest_digest(None)  # type: ignore[arg-type]


class TestCanonicalRendering(unittest.TestCase):
    def test_render_format(self) -> None:
        manifest = DirectoryManifest(entries=(FileDigest("a", HEX_A, 3), FileDigest("b/c", HEX_B, 0)))
        self.assertEqual(render_manifest(manifest), f"{HEX_A}  3  a\n{HEX_B}  0  b/c\n")

    def test_digest_is_sha256_of_render(self) -> None:
        manifest = DirectoryManifest(entries=(FileDigest("a", HEX_A, 3),))
        self.assertEqual(manifest_digest(manifest), sha(render_manifest(manifest).encode()))

    def test_digest_changes_with_path(self) -> None:
        one = DirectoryManifest(entries=(FileDigest("a", HEX_A, 3),))
        two = DirectoryManifest(entries=(FileDigest("b", HEX_A, 3),))
        self.assertNotEqual(manifest_digest(one), manifest_digest(two))

    def test_digest_changes_with_size(self) -> None:
        one = DirectoryManifest(entries=(FileDigest("a", HEX_A, 3),))
        two = DirectoryManifest(entries=(FileDigest("a", HEX_A, 4),))
        self.assertNotEqual(manifest_digest(one), manifest_digest(two))


class TestDiffManifests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = DirectoryManifest(
            entries=(FileDigest("a", HEX_A, 1), FileDigest("b", HEX_A, 1), FileDigest("c", HEX_A, 1))
        )

    def test_identical_manifests_have_empty_diff(self) -> None:
        diff = diff_manifests(self.base, self.base)
        self.assertEqual(diff, ManifestDiff())
        self.assertTrue(diff.is_empty)

    def test_added_removed_changed(self) -> None:
        new = DirectoryManifest(
            entries=(FileDigest("a", HEX_B, 1), FileDigest("c", HEX_A, 1), FileDigest("d", HEX_A, 1))
        )
        diff = diff_manifests(self.base, new)
        self.assertEqual(diff.added, ("d",))
        self.assertEqual(diff.removed, ("b",))
        self.assertEqual(diff.changed, ("a",))
        self.assertFalse(diff.is_empty)

    def test_size_only_change_is_reported(self) -> None:
        new = DirectoryManifest(
            entries=(FileDigest("a", HEX_A, 2), FileDigest("b", HEX_A, 1), FileDigest("c", HEX_A, 1))
        )
        self.assertEqual(diff_manifests(self.base, new).changed, ("a",))

    def test_diff_against_empty_lists_everything_as_added(self) -> None:
        diff = diff_manifests(DirectoryManifest(), self.base)
        self.assertEqual(diff.added, ("a", "b", "c"))
        self.assertEqual(diff.removed, ())

    def test_diff_is_sorted(self) -> None:
        new = DirectoryManifest()
        diff = diff_manifests(self.base, new)
        self.assertEqual(diff.removed, ("a", "b", "c"))

    def test_diff_rejects_non_manifest_old(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(None, self.base)  # type: ignore[arg-type]

    def test_diff_rejects_non_manifest_new(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(self.base, {})  # type: ignore[arg-type]

    def test_diff_end_to_end_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "keep.txt", b"1")
            write(root, "gone.txt", b"2")
            write(root, "edit.txt", b"3")
            old = build_manifest(root)
            (root / "gone.txt").unlink()
            write(root, "edit.txt", b"33")
            write(root, "new.txt", b"4")
            diff = diff_manifests(old, build_manifest(root))
            self.assertEqual(diff.added, ("new.txt",))
            self.assertEqual(diff.removed, ("gone.txt",))
            self.assertEqual(diff.changed, ("edit.txt",))


class TestManifestDiffDataclass(unittest.TestCase):
    def test_is_empty_false_when_only_added(self) -> None:
        self.assertFalse(ManifestDiff(added=("x",)).is_empty)

    def test_is_empty_false_when_only_removed(self) -> None:
        self.assertFalse(ManifestDiff(removed=("x",)).is_empty)

    def test_is_empty_false_when_only_changed(self) -> None:
        self.assertFalse(ManifestDiff(changed=("x",)).is_empty)


if __name__ == "__main__":
    unittest.main()
