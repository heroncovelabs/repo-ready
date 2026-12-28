import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_046 import (
    DirectoryManifest,
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    build_manifest,
    diff_manifests,
)

GOOD = "a" * 64
OTHER = "b" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"x") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TestEntryValidation(unittest.TestCase):
    def test_valid_entry(self) -> None:
        entry = ManifestEntry("a/b.txt", 3, GOOD)
        self.assertEqual((entry.path, entry.size, entry.sha256), ("a/b.txt", 3, GOOD))

    def test_zero_size_allowed(self) -> None:
        self.assertEqual(ManifestEntry("empty", 0, GOOD).size, 0)

    def test_large_size_allowed(self) -> None:
        self.assertEqual(ManifestEntry("big", 10**30, GOOD).size, 10**30)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(b"a", 1, GOOD)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("", 1, GOOD)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("/etc/passwd", 1, GOOD)

    def test_dotdot_path_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a/../b", 1, GOOD)

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("./a", 1, GOOD)

    def test_double_slash_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a//b", 1, GOOD)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a\\b", 1, GOOD)

    def test_newline_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a\nb", 1, GOOD)

    def test_nul_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a\x00b", 1, GOOD)

    def test_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a\ud800", 1, GOOD)

    def test_size_must_be_int(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", 1.0, GOOD)  # type: ignore[arg-type]

    def test_size_bool_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", True, GOOD)  # type: ignore[arg-type]

    def test_size_negative_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", -1, GOOD)

    def test_sha256_wrong_length_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", 1, "a" * 63)

    def test_sha256_uppercase_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", 1, "A" * 64)

    def test_sha256_non_str_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", 1, ["a" * 64])  # type: ignore[arg-type]

    def test_sha256_newline_suffix_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", 1, GOOD + "\n")


class TestManifestValidation(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = DirectoryManifest(())
        self.assertEqual(manifest.paths(), ())
        self.assertEqual(manifest.digest, hashlib.sha256(b"").hexdigest())

    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest([ManifestEntry("a", 1, GOOD)])  # type: ignore[arg-type]

    def test_entries_must_be_manifest_entries(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest((("a", 1, GOOD),))  # type: ignore[arg-type]

    def test_entries_must_be_sorted(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest((ManifestEntry("b", 1, GOOD), ManifestEntry("a", 1, GOOD)))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            DirectoryManifest((ManifestEntry("a", 1, GOOD), ManifestEntry("a", 1, OTHER)))

    def test_bytes_ordering_is_used(self) -> None:
        # "Z" (0x5a) sorts before "a" (0x61) by UTF-8 bytes.
        manifest = DirectoryManifest((ManifestEntry("Z", 1, GOOD), ManifestEntry("a", 1, GOOD)))
        self.assertEqual(manifest.paths(), ("Z", "a"))

    def test_digest_is_deterministic(self) -> None:
        entries = (ManifestEntry("a", 1, GOOD), ManifestEntry("b", 2, OTHER))
        expected = hashlib.sha256(
            f"{GOOD}  1  a\n{OTHER}  2  b\n".encode()
        ).hexdigest()
        self.assertEqual(DirectoryManifest(entries).digest, expected)
        self.assertEqual(DirectoryManifest(entries).digest, expected)

    def test_digest_changes_with_size(self) -> None:
        a = DirectoryManifest((ManifestEntry("a", 1, GOOD),))
        b = DirectoryManifest((ManifestEntry("a", 2, GOOD),))
        self.assertNotEqual(a.digest, b.digest)

    def test_digest_changes_with_path(self) -> None:
        a = DirectoryManifest((ManifestEntry("a", 1, GOOD),))
        b = DirectoryManifest((ManifestEntry("c", 1, GOOD),))
        self.assertNotEqual(a.digest, b.digest)


class TestBuildManifestHappy(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, hashlib.sha256(b"").hexdigest())

    def test_single_file(self) -> None:
        self.write("f.txt", b"hello")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, (ManifestEntry("f.txt", 5, sha(b"hello")),))

    def test_nested_paths_use_forward_slashes(self) -> None:
        self.write("a/b/c.txt", b"1")
        self.assertEqual(build_manifest(self.root).paths(), ("a/b/c.txt",))

    def test_entries_sorted_regardless_of_creation_order(self) -> None:
        for name in ("z.txt", "m/x.txt", "a.txt", "B.txt"):
            self.write(name)
        self.assertEqual(
            build_manifest(self.root).paths(), ("B.txt", "a.txt", "m/x.txt", "z.txt")
        )

    def test_same_content_same_digest_across_trees(self) -> None:
        other = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, other, True)
        self.write("d/f.txt", b"same")
        (other / "d").mkdir()
        (other / "d" / "f.txt").write_bytes(b"same")
        self.assertEqual(build_manifest(self.root).digest, build_manifest(other).digest)

    def test_content_change_changes_digest(self) -> None:
        self.write("f.txt", b"one")
        before = build_manifest(self.root).digest
        self.write("f.txt", b"two")
        self.assertNotEqual(before, build_manifest(self.root).digest)

    def test_large_file_hashed_in_chunks(self) -> None:
        data = os.urandom(3 * (1 << 16) + 17)
        self.write("big.bin", data)
        self.assertEqual(build_manifest(self.root).entries[0].sha256, sha(data))
        self.assertEqual(build_manifest(self.root).entries[0].size, len(data))

    def test_accepts_path_like_root(self) -> None:
        self.write("f.txt")
        self.assertEqual(build_manifest(self.root).paths(), ("f.txt",))

    def test_accepts_str_root(self) -> None:
        self.write("f.txt")
        self.assertEqual(build_manifest(str(self.root)).paths(), ("f.txt",))

    def test_empty_directories_not_recorded(self) -> None:
        (self.root / "empty").mkdir()
        self.assertEqual(build_manifest(self.root).entries, ())


class TestExclusions(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py")
        self.write("skip.pyc")
        self.write("pkg/mod.py")
        self.write("pkg/mod.pyc")
        self.write("build/out.bin")

    def test_no_exclude_keeps_everything(self) -> None:
        self.assertEqual(len(build_manifest(self.root).entries), 5)

    def test_none_exclude_same_as_empty(self) -> None:
        self.assertEqual(build_manifest(self.root, None), build_manifest(self.root, []))

    def test_extension_glob_matches_nested_files(self) -> None:
        paths = build_manifest(self.root, ["*.pyc"]).paths()
        self.assertNotIn("skip.pyc", paths)
        self.assertNotIn("pkg/mod.pyc", paths)
        self.assertIn("pkg/mod.py", paths)

    def test_directory_pattern_prunes_subtree(self) -> None:
        self.assertNotIn("build/out.bin", build_manifest(self.root, ["build"]).paths())

    def test_directory_glob_prunes_subtree(self) -> None:
        self.assertNotIn("build/out.bin", build_manifest(self.root, ["bu*"]).paths())

    def test_exclude_is_case_sensitive(self) -> None:
        self.assertIn("skip.pyc", build_manifest(self.root, ["*.PYC"]).paths())

    def test_exclude_accepts_tuple_and_generator(self) -> None:
        a = build_manifest(self.root, ("*.pyc",))
        b = build_manifest(self.root, (p for p in ["*.pyc"]))
        self.assertEqual(a, b)

    def test_exclude_not_matching_changes_nothing(self) -> None:
        self.assertEqual(build_manifest(self.root, ["*.nomatch"]), build_manifest(self.root))

    def test_exclude_str_rejected_not_iterated(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, "*.pyc")

    def test_exclude_bytes_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, b"*.pyc")  # type: ignore[arg-type]

    def test_exclude_non_iterable_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, 5)  # type: ignore[arg-type]

    def test_exclude_non_str_item_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, ["*.pyc", 3])  # type: ignore[list-item]

    def test_exclude_empty_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, [""])

    def test_exclude_list_item_list_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, [["*.pyc"]])  # type: ignore[list-item]


class TestBuildManifestErrors(TreeTestCase):
    def test_root_must_be_str_or_path(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(42)  # type: ignore[arg-type]

    def test_root_bytes_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(b"/tmp")  # type: ignore[arg-type]

    def test_root_none_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(None)  # type: ignore[arg-type]

    def test_root_empty_string_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("")

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "missing")

    def test_root_file_rejected(self) -> None:
        self.write("f.txt")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "f.txt")

    def test_file_symlink_rejected(self) -> None:
        self.write("target.txt")
        os.symlink(self.root / "target.txt", self.root / "link.txt")
        with self.assertRaises(TreeDigestError) as ctx:
            build_manifest(self.root)
        self.assertIn("link.txt", str(ctx.exception))

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink(self.root / "nowhere", self.root / "dangling")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_directory_symlink_rejected(self) -> None:
        self.write("real/f.txt")
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_symlink_excluded_by_pattern_is_skipped(self) -> None:
        os.symlink(self.root, self.root / "loop.lnk")
        self.assertEqual(build_manifest(self.root, ["*.lnk"]).entries, ())

    def test_root_symlink_rejected(self) -> None:
        self.write("f.txt")
        alias = self.root.parent / "alias"
        os.symlink(self.root, alias)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        with self.assertRaises(TreeDigestError):
            build_manifest(alias)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs mkfifo")
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "permissions not enforced")
    def test_unreadable_file_rejected(self) -> None:
        self.write("secret.txt")
        (self.root / "secret.txt").chmod(0)
        self.addCleanup(lambda: (self.root / "secret.txt").chmod(0o644))
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)


class TestDiff(unittest.TestCase):
    def m(self, *specs: tuple[str, int, str]) -> DirectoryManifest:
        return DirectoryManifest(tuple(ManifestEntry(p, s, d) for p, s, d in specs))

    def test_identical(self) -> None:
        a = self.m(("a", 1, GOOD))
        diff = diff_manifests(a, a)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, ManifestDiff((), (), ()))

    def test_added(self) -> None:
        diff = diff_manifests(self.m(), self.m(("x", 1, GOOD)))
        self.assertEqual(diff.added, ("x",))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_manifests(self.m(("x", 1, GOOD)), self.m())
        self.assertEqual(diff.removed, ("x",))

    def test_changed_digest(self) -> None:
        diff = diff_manifests(self.m(("x", 1, GOOD)), self.m(("x", 1, OTHER)))
        self.assertEqual(diff.changed, ("x",))

    def test_changed_size(self) -> None:
        diff = diff_manifests(self.m(("x", 1, GOOD)), self.m(("x", 2, GOOD)))
        self.assertEqual(diff.changed, ("x",))

    def test_results_sorted(self) -> None:
        a = self.m(("c", 1, GOOD), ("d", 1, GOOD), ("e", 1, GOOD))
        b = self.m(("a", 1, GOOD), ("c", 1, OTHER), ("d", 1, GOOD))
        diff = diff_manifests(a, b)
        self.assertEqual(diff.added, ("a",))
        self.assertEqual(diff.removed, ("e",))
        self.assertEqual(diff.changed, ("c",))

    def test_diff_is_symmetric_in_added_removed(self) -> None:
        a, b = self.m(("x", 1, GOOD)), self.m(("y", 1, GOOD))
        forward, backward = diff_manifests(a, b), diff_manifests(b, a)
        self.assertEqual(forward.added, backward.removed)
        self.assertEqual(forward.removed, backward.added)

    def test_diff_rejects_non_manifest(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(self.m(), None)  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            diff_manifests([], self.m())  # type: ignore[arg-type]

    def test_diff_rejects_tuple_of_entries(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(self.m(), (ManifestEntry("a", 1, GOOD),))  # type: ignore[arg-type]


class TestEndToEnd(TreeTestCase):
    def test_build_then_diff_detects_edit(self) -> None:
        self.write("a.txt", b"1")
        self.write("b.txt", b"2")
        first = build_manifest(self.root)
        self.write("b.txt", b"3")
        self.write("c.txt", b"4")
        second = build_manifest(self.root)
        diff = diff_manifests(first, second)
        self.assertEqual((diff.added, diff.removed, diff.changed), (("c.txt",), (), ("b.txt",)))

    def test_exclusion_hides_change_from_diff(self) -> None:
        self.write("a.txt")
        first = build_manifest(self.root, ["*.log"])
        self.write("debug.log", b"noise")
        second = build_manifest(self.root, ["*.log"])
        self.assertTrue(diff_manifests(first, second).identical)


if __name__ == "__main__":
    unittest.main()
