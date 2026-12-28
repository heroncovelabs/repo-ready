import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_016 import (
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_tree_manifest,
    diff_manifests,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class TestBuildTreeManifest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_directory(self) -> None:
        manifest = build_tree_manifest(self.root)
        self.assertEqual(manifest.entries, {})
        self.assertEqual(len(manifest), 0)
        self.assertEqual(manifest.digest, hashlib.sha256(b"").hexdigest())

    def test_hashes_files_with_sorted_relative_posix_paths(self) -> None:
        write(self.root, "b.txt", b"beta")
        write(self.root, "a/x.txt", b"ax")
        write(self.root, "a/deep/y.txt", b"")
        manifest = build_tree_manifest(self.root)
        self.assertEqual(
            list(manifest.entries.items()),
            [
                ("a/deep/y.txt", sha(b"")),
                ("a/x.txt", sha(b"ax")),
                ("b.txt", sha(b"beta")),
            ],
        )

    def test_digest_is_canonical_and_known(self) -> None:
        write(self.root, "f", b"hello")
        manifest = build_tree_manifest(self.root)
        expected = hashlib.sha256(b"f\0" + sha(b"hello").encode("ascii") + b"\n").hexdigest()
        self.assertEqual(manifest.digest, expected)

    def test_is_deterministic(self) -> None:
        write(self.root, "one", b"1")
        write(self.root, "d/two", b"2")
        self.assertEqual(build_tree_manifest(self.root), build_tree_manifest(self.root))

    def test_digest_changes_with_content_and_name(self) -> None:
        write(self.root, "f", b"v1")
        first = build_tree_manifest(self.root).digest
        write(self.root, "f", b"v2")
        second = build_tree_manifest(self.root).digest
        self.assertNotEqual(first, second)
        (self.root / "f").rename(self.root / "g")
        self.assertNotEqual(build_tree_manifest(self.root).digest, second)

    def test_glob_exclusion_of_files(self) -> None:
        write(self.root, "keep.py", b"k")
        write(self.root, "skip.pyc", b"s")
        write(self.root, "pkg/mod.pyc", b"m")
        manifest = build_tree_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual(list(manifest.entries), ["keep.py"])

    def test_exclusion_of_directory_excludes_children(self) -> None:
        write(self.root, "build/a.txt", b"a")
        write(self.root, "build/sub/b.txt", b"b")
        write(self.root, "src/c.txt", b"c")
        manifest = build_tree_manifest(self.root, exclude=["build"])
        self.assertEqual(list(manifest.entries), ["src/c.txt"])

    def test_exclusion_with_path_glob(self) -> None:
        write(self.root, "docs/a.md", b"a")
        write(self.root, "docs/b.txt", b"b")
        write(self.root, "README.md", b"r")
        manifest = build_tree_manifest(self.root, exclude=["docs/*.md"])
        self.assertEqual(sorted(manifest.entries), ["README.md", "docs/b.txt"])

    def test_no_exclusion_matches_everything(self) -> None:
        write(self.root, "x", b"x")
        self.assertEqual(list(build_tree_manifest(self.root, exclude=()).entries), ["x"])

    def test_excluding_everything_gives_empty_manifest(self) -> None:
        write(self.root, "x.txt", b"x")
        manifest = build_tree_manifest(self.root, exclude=("*",))
        self.assertEqual(manifest, TreeManifest(entries={}))

    def test_symlink_file_is_rejected(self) -> None:
        write(self.root, "real.txt", b"r")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        with self.assertRaises(TreeDigestError):
            build_tree_manifest(self.root)

    def test_symlink_directory_is_rejected(self) -> None:
        write(self.root, "real/a.txt", b"a")
        try:
            os.symlink(self.root / "real", self.root / "linkdir", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        with self.assertRaises(TreeDigestError):
            build_tree_manifest(self.root)

    def test_symlink_inside_excluded_directory_is_not_inspected(self) -> None:
        write(self.root, "build/real.txt", b"r")
        write(self.root, "src/keep.txt", b"k")
        try:
            os.symlink(self.root / "build" / "real.txt", self.root / "build" / "inner.lnk")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        manifest = build_tree_manifest(self.root, exclude=["build"])
        self.assertEqual(list(manifest.entries), ["src/keep.txt"])

    def test_excluded_symlink_is_not_inspected(self) -> None:
        write(self.root, "real.txt", b"r")
        try:
            os.symlink(self.root / "real.txt", self.root / "skip.lnk")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        manifest = build_tree_manifest(self.root, exclude=["*.lnk"])
        self.assertEqual(list(manifest.entries), ["real.txt"])

    def test_root_must_be_existing_directory(self) -> None:
        write(self.root, "file.txt", b"f")
        for bad in (self.root / "missing", self.root / "file.txt"):
            with self.subTest(bad=str(bad)), self.assertRaises(TreeDigestError):
                build_tree_manifest(bad)

    def test_root_must_be_path_like(self) -> None:
        for bad in (None, 3, b"bytes-path"):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_tree_manifest(bad)  # type: ignore[arg-type]

    def test_accepts_str_root(self) -> None:
        write(self.root, "s.txt", b"s")
        self.assertEqual(list(build_tree_manifest(str(self.root)).entries), ["s.txt"])

    def test_rejects_invalid_exclude_values(self) -> None:
        for bad in ("*.py", ["ok", ""], ["   "], [3], [None]):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_tree_manifest(self.root, exclude=bad)  # type: ignore[arg-type]


class TestDiffManifests(unittest.TestCase):
    def manifest(self, **files: bytes) -> TreeManifest:
        return TreeManifest(entries={k: sha(v) for k, v in sorted(files.items())})

    def test_identical_manifests_have_empty_diff(self) -> None:
        old = self.manifest(a=b"1", b=b"2")
        diff = diff_manifests(old, self.manifest(a=b"1", b=b"2"))
        self.assertEqual(diff, ManifestDiff(added=(), removed=(), changed=()))
        self.assertTrue(diff.is_empty)

    def test_added_removed_changed(self) -> None:
        old = self.manifest(keep=b"k", gone=b"g", edit=b"v1")
        new = self.manifest(keep=b"k", edit=b"v2", fresh=b"f", zeta=b"z")
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("fresh", "zeta"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.changed, ("edit",))
        self.assertFalse(diff.is_empty)

    def test_empty_versus_populated(self) -> None:
        empty = TreeManifest(entries={})
        populated = self.manifest(x=b"x")
        self.assertEqual(diff_manifests(empty, populated).added, ("x",))
        self.assertEqual(diff_manifests(populated, empty).removed, ("x",))

    def test_diff_from_real_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.txt", b"one")
            before = build_tree_manifest(root)
            write(root, "a.txt", b"two")
            write(root, "new.txt", b"n")
            after = build_tree_manifest(root)
            diff = diff_manifests(before, after)
            self.assertEqual(diff.added, ("new.txt",))
            self.assertEqual(diff.removed, ())
            self.assertEqual(diff.changed, ("a.txt",))

    def test_non_hex_digest_of_correct_length_is_rejected(self) -> None:
        good = self.manifest(a=b"a")
        bad = TreeManifest(entries={"a": "g" * 64})
        with self.assertRaises(TreeDigestError):
            diff_manifests(bad, good)

    def test_same_content_under_same_path_is_not_changed(self) -> None:
        old = self.manifest(a=b"same", b=b"other")
        new = self.manifest(b=b"other", a=b"same")
        self.assertTrue(diff_manifests(old, new).is_empty)

    def test_rejects_non_manifest_inputs(self) -> None:
        good = self.manifest(a=b"a")
        with self.assertRaises(TreeDigestError):
            diff_manifests({"a": sha(b"a")}, good)  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            diff_manifests(good, None)  # type: ignore[arg-type]

    def test_rejects_malformed_entries(self) -> None:
        good = self.manifest(a=b"a")
        bad_cases = [
            TreeManifest(entries={"": sha(b"x")}),
            TreeManifest(entries={"a": "xyz"}),
            TreeManifest(entries={"a": "A" * 64}),
            TreeManifest(entries={"a": 5}),  # type: ignore[dict-item]
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                diff_manifests(bad, good)
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                diff_manifests(good, bad)


if __name__ == "__main__":
    unittest.main()
