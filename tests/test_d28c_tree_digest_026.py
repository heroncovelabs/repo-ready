import dataclasses
import hashlib
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_026 import (
    FileDigest,
    Manifest,
    ManifestDiff,
    TreeDigestError,
    build_manifest,
    diff_manifests,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"x") -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


class TestBuildHappyPath(TempTreeCase):
    def test_empty_directory_gives_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(len(manifest.digest), 64)

    def test_single_file_hash_and_size(self) -> None:
        self.write("a.txt", b"hello\n")
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry, FileDigest(path="a.txt", size=6, sha256=sha(b"hello\n")))

    def test_nested_files_use_posix_relative_paths(self) -> None:
        self.write("pkg/sub/mod.py", b"1")
        self.write("pkg/top.py", b"2")
        paths = [e.path for e in build_manifest(self.root).entries]
        self.assertEqual(paths, ["pkg/sub/mod.py", "pkg/top.py"])

    def test_empty_directories_are_not_entries(self) -> None:
        (self.root / "empty").mkdir()
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_accepts_pathlike_and_str(self) -> None:
        self.write("f", b"z")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = os.urandom(3 * (1 << 16) + 17)
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry.size, len(data))
        self.assertEqual(entry.sha256, sha(data))

    def test_zero_byte_file(self) -> None:
        self.write("empty.txt", b"")
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (0, sha(b"")))


class TestDeterminism(TempTreeCase):
    def test_same_content_gives_same_digest_in_other_location(self) -> None:
        self.write("a/x", b"1")
        self.write("b.txt", b"2")
        other = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(other, ignore_errors=True))
        (other / "a").mkdir()
        (other / "a" / "x").write_bytes(b"1")
        (other / "b.txt").write_bytes(b"2")
        self.assertEqual(build_manifest(self.root).digest, build_manifest(other).digest)

    def test_creation_order_does_not_change_digest(self) -> None:
        self.write("one", b"1")
        self.write("two", b"2")
        first = build_manifest(self.root).digest
        (self.root / "one").unlink()
        self.write("one", b"1")
        self.assertEqual(build_manifest(self.root).digest, first)

    def test_entries_sorted_by_utf8_bytes(self) -> None:
        self.write("Z", b"1")
        self.write("a", b"2")
        self.write("é", b"3")
        paths = [e.path for e in build_manifest(self.root).entries]
        self.assertEqual(paths, sorted(paths, key=lambda p: p.encode("utf-8")))
        self.assertEqual(paths, ["Z", "a", "é"])

    def test_digest_is_length_delimited(self) -> None:
        # "ab" + "c" and "a" + "bc" must not collide through concatenation.
        m1 = Manifest((FileDigest("ab", 1, SHA_A), FileDigest("c", 1, SHA_B)))
        m2 = Manifest((FileDigest("a", 1, SHA_A), FileDigest("bc", 1, SHA_B)))
        self.assertNotEqual(m1.digest, m2.digest)

    def test_digest_changes_with_content(self) -> None:
        self.write("f", b"one")
        before = build_manifest(self.root).digest
        self.write("f", b"two")
        self.assertNotEqual(build_manifest(self.root).digest, before)


class TestExclusions(TempTreeCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py", b"k")
        self.write("mod.pyc", b"c")
        self.write("pkg/inner.pyc", b"c")
        self.write("pkg/inner.py", b"i")
        self.write("build/out.bin", b"o")

    def paths(self, *patterns: str) -> list[str]:
        return [e.path for e in build_manifest(self.root, exclude=patterns).entries]

    def test_no_exclusions_by_default(self) -> None:
        self.assertEqual(len(self.paths()), 5)

    def test_basename_glob_applies_at_any_depth(self) -> None:
        self.assertNotIn("pkg/inner.pyc", self.paths("*.pyc"))
        self.assertNotIn("mod.pyc", self.paths("*.pyc"))

    def test_directory_name_prunes_subtree(self) -> None:
        self.assertFalse(any(p.startswith("build/") for p in self.paths("build")))

    def test_relative_path_pattern(self) -> None:
        result = self.paths("pkg/*.py")
        self.assertNotIn("pkg/inner.py", result)
        self.assertIn("keep.py", result)

    def test_exclusion_is_case_sensitive(self) -> None:
        self.assertIn("mod.pyc", self.paths("*.PYC"))

    def test_empty_exclude_iterable_is_allowed(self) -> None:
        self.assertEqual(build_manifest(self.root, exclude=[]), build_manifest(self.root))

    def test_exclude_accepts_tuple_and_frozenset(self) -> None:
        a = build_manifest(self.root, exclude=("*.pyc",))
        b = build_manifest(self.root, exclude=frozenset({"*.pyc"}))
        self.assertEqual(a, b)

    def test_excluding_everything_gives_empty_manifest(self) -> None:
        self.assertEqual(build_manifest(self.root, exclude=["*"]).entries, ())


class TestSymlinkRejection(TempTreeCase):
    def setUp(self) -> None:
        super().setUp()
        self.skip_if_no_symlinks()

    def skip_if_no_symlinks(self) -> None:
        probe = self.root / "probe"
        try:
            os.symlink(self.root, probe)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        probe.unlink()

    def test_file_symlink_rejected(self) -> None:
        self.write("real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            build_manifest(self.root)

    def test_directory_symlink_rejected(self) -> None:
        self.write("real/x", b"r")
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_symlink_root_rejected(self) -> None:
        self.write("real/x", b"r")
        link = Path(self.root.parent) / "rootlink"
        os.symlink(self.root / "real", link)
        self.addCleanup(lambda: link.unlink(missing_ok=True))
        with self.assertRaisesRegex(TreeDigestError, "root"):
            build_manifest(link)

    def test_excluded_symlink_is_not_examined(self) -> None:
        self.write("f", b"1")
        os.symlink(self.root / "f", self.root / "skip.lnk")
        self.assertEqual([e.path for e in build_manifest(self.root, exclude=["*.lnk"]).entries], ["f"])


class TestSpecialFiles(TempTreeCase):
    @unittest.skipUnless(hasattr(os, "mkfifo"), "no mkfifo")
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "non-regular"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "no unix sockets")
    def test_socket_rejected(self) -> None:
        sock_dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(sock_dir, ignore_errors=True))
        path = sock_dir / "s"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(server.close)
        try:
            server.bind(str(path))
        except OSError:
            self.skipTest("cannot bind unix socket")
        os.rename(path, self.root / "sock")
        with self.assertRaisesRegex(TreeDigestError, "non-regular"):
            build_manifest(self.root)


class TestBuildInvalidInput(TempTreeCase):
    def test_root_wrong_type(self) -> None:
        for bad in (None, 3, b"/tmp", ["/tmp"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_manifest(bad)  # type: ignore[arg-type]

    def test_root_empty_string(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("")

    def test_root_with_nul(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("a\x00b")

    def test_root_missing(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.root / "nope")

    def test_root_is_file(self) -> None:
        self.write("f", b"1")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "f")

    def test_exclude_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="*.pyc")  # type: ignore[arg-type]

    def test_exclude_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=5)  # type: ignore[arg-type]

    def test_exclude_non_str_item_rejected(self) -> None:
        for bad in ([["*.pyc"]], [b"*.pyc"], [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_manifest(self.root, exclude=bad)  # type: ignore[arg-type]

    def test_exclude_empty_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=[""])

    def test_exclude_nul_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=["a\x00"])

    def test_non_utf8_filename_rejected(self) -> None:
        name = os.fsdecode(b"bad\xff.txt")
        try:
            (self.root / name).write_bytes(b"x")
        except (OSError, UnicodeError):
            self.skipTest("filesystem cannot store undecodable names")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file name"):
            build_manifest(self.root)

    def test_unreadable_file_raises_tree_error(self) -> None:
        if os.name != "posix" or os.geteuid() == 0:
            self.skipTest("permission semantics unavailable (root or non-posix)")
        self.write("locked", b"x")
        (self.root / "locked").chmod(0)
        self.addCleanup(lambda: (self.root / "locked").chmod(0o644))
        with self.assertRaisesRegex(TreeDigestError, "cannot read"):
            build_manifest(self.root)


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        FileDigest(path="a/b.txt", size=0, sha256=SHA_A)

    def test_frozen(self) -> None:
        entry = FileDigest("a", 1, SHA_A)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.size = 2  # type: ignore[misc]

    def test_path_wrong_type(self) -> None:
        for bad in (None, b"a", 1, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FileDigest(path=bad, size=1, sha256=SHA_A)  # type: ignore[arg-type]

    def test_path_invalid_values(self) -> None:
        for bad in ("", "/abs", "a//b", "./a", "a/../b", "a/", "a\\b", "a\x00b", "a/."):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                FileDigest(path=bad, size=1, sha256=SHA_A)

    def test_path_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            FileDigest(path="a\udc80", size=1, sha256=SHA_A)

    def test_size_bool_and_float_rejected(self) -> None:
        for bad in (True, False, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FileDigest(path="a", size=bad, sha256=SHA_A)  # type: ignore[arg-type]

    def test_size_huge_int_accepted_and_negative_rejected(self) -> None:
        FileDigest(path="a", size=10**30, sha256=SHA_A)
        with self.assertRaises(TreeDigestError):
            FileDigest(path="a", size=-1, sha256=SHA_A)

    def test_sha_wrong_type(self) -> None:
        for bad in (None, b"a" * 64, ["a" * 64]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FileDigest(path="a", size=1, sha256=bad)  # type: ignore[arg-type]

    def test_sha_wrong_format(self) -> None:
        for bad in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 63 + "\n"):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                FileDigest(path="a", size=1, sha256=bad)


class TestManifestValidation(unittest.TestCase):
    def test_empty_valid(self) -> None:
        self.assertEqual(Manifest(()).entries, ())

    def test_entries_must_be_tuple(self) -> None:
        for bad in ([FileDigest("a", 1, SHA_A)], None, "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Manifest(bad)  # type: ignore[arg-type]

    def test_entries_must_be_file_digests(self) -> None:
        for bad in ((("a", 1, SHA_A),), (None,), (1,)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Manifest(bad)  # type: ignore[arg-type]

    def test_unsorted_entries_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest((FileDigest("b", 1, SHA_A), FileDigest("a", 1, SHA_A)))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest((FileDigest("a", 1, SHA_A), FileDigest("a", 2, SHA_B)))

    def test_digest_is_stable_string(self) -> None:
        m = Manifest((FileDigest("a", 1, SHA_A),))
        self.assertEqual(m.digest, Manifest((FileDigest("a", 1, SHA_A),)).digest)
        self.assertNotEqual(m.digest, Manifest((FileDigest("a", 2, SHA_A),)).digest)


class TestDiffManifests(TempTreeCase):
    def test_identical(self) -> None:
        self.write("a", b"1")
        m = build_manifest(self.root)
        diff = diff_manifests(m, m)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, ManifestDiff((), (), ()))

    def test_added_removed_modified_sorted(self) -> None:
        self.write("keep", b"same")
        self.write("gone_b", b"1")
        self.write("gone_a", b"1")
        self.write("changed", b"old")
        before = build_manifest(self.root)
        (self.root / "gone_a").unlink()
        (self.root / "gone_b").unlink()
        self.write("changed", b"new")
        self.write("new_z", b"1")
        self.write("new_a", b"1")
        after = build_manifest(self.root)
        diff = diff_manifests(before, after)
        self.assertFalse(diff.identical)
        self.assertEqual(diff.added, ("new_a", "new_z"))
        self.assertEqual(diff.removed, ("gone_a", "gone_b"))
        self.assertEqual(diff.modified, ("changed",))

    def test_same_size_different_content_is_modified(self) -> None:
        m1 = Manifest((FileDigest("f", 1, SHA_A),))
        m2 = Manifest((FileDigest("f", 1, SHA_B),))
        self.assertEqual(diff_manifests(m1, m2).modified, ("f",))

    def test_diff_is_directional_for_added_and_removed(self) -> None:
        empty = Manifest(())
        full = Manifest((FileDigest("f", 1, SHA_A),))
        self.assertEqual(diff_manifests(empty, full).added, ("f",))
        self.assertEqual(diff_manifests(full, empty).removed, ("f",))

    def test_diff_of_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).identical)

    def test_diff_ordering_uses_utf8_bytes(self) -> None:
        after = Manifest((FileDigest("z", 1, SHA_A), FileDigest("é", 1, SHA_A)))
        diff = diff_manifests(Manifest(()), after)
        self.assertEqual(diff.added, ("z", "é"))

    def test_wrong_types_rejected(self) -> None:
        m = Manifest(())
        for a, b in ((None, m), (m, "x"), ([], m), (m, {})):
            with self.subTest(a=a, b=b), self.assertRaises(TypeError):
                diff_manifests(a, b)  # type: ignore[arg-type]

    def test_manifest_diff_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ManifestDiff((), (), ()).added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
