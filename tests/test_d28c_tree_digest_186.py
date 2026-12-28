import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_186 import (
    MANIFEST_VERSION,
    Manifest,
    ManifestDiff,
    ManifestEntry,
    SymlinkRejectedError,
    TreeDigestError,
    build_manifest,
    diff_manifests,
    manifest_digest,
    tree_digest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes = b"") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TestManifestEntry(unittest.TestCase):
    def test_valid_entry(self) -> None:
        entry = ManifestEntry(path="a/b.txt", size=0, sha256=SHA_A)
        self.assertEqual(entry.path, "a/b.txt")

    def test_is_frozen(self) -> None:
        entry = ManifestEntry(path="a", size=1, sha256=SHA_A)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.size = 2  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ManifestEntry(path=b"a", size=1, sha256=SHA_A)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(path="", size=1, sha256=SHA_A)

    def test_path_must_not_be_absolute(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(path="/etc/passwd", size=1, sha256=SHA_A)

    def test_path_must_not_contain_backslash(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(path="a\\b", size=1, sha256=SHA_A)

    def test_path_must_not_have_dot_segments(self) -> None:
        for bad in ("a/../b", "./a", "a/./b", "a//b", "a/"):
            with self.subTest(path=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path=bad, size=1, sha256=SHA_A)

    def test_path_must_not_contain_newline_or_nul(self) -> None:
        for bad in ("a\nb", "a\rb", "a\0b"):
            with self.subTest(path=repr(bad)), self.assertRaises(TreeDigestError):
                ManifestEntry(path=bad, size=1, sha256=SHA_A)

    def test_size_rejects_bool_and_float(self) -> None:
        for bad in (True, 1.0):
            with self.subTest(size=bad), self.assertRaises(TypeError):
                ManifestEntry(path="a", size=bad, sha256=SHA_A)  # type: ignore[arg-type]

    def test_size_must_be_non_negative(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry(path="a", size=-1, sha256=SHA_A)

    def test_size_accepts_boundary_zero(self) -> None:
        self.assertEqual(ManifestEntry(path="a", size=0, sha256=SHA_A).size, 0)

    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ManifestEntry(path="a", size=1, sha256=b"a" * 64)  # type: ignore[arg-type]

    def test_sha256_must_be_64_lowercase_hex(self) -> None:
        for bad in ("a" * 63, "a" * 65, "A" * 64, "g" * 64, ""):
            with self.subTest(sha=bad), self.assertRaises(TreeDigestError):
                ManifestEntry(path="a", size=1, sha256=bad)


class TestManifest(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = Manifest(entries=())
        self.assertEqual(len(manifest), 0)

    def test_entries_must_be_tuple(self) -> None:
        entry = ManifestEntry(path="a", size=1, sha256=SHA_A)
        with self.assertRaises(TypeError):
            Manifest(entries=[entry])  # type: ignore[arg-type]

    def test_entries_must_be_manifest_entries(self) -> None:
        with self.assertRaises(TypeError):
            Manifest(entries=(("a", 1, SHA_A),))  # type: ignore[arg-type]

    def test_duplicate_paths_rejected(self) -> None:
        entry = ManifestEntry(path="a", size=1, sha256=SHA_A)
        with self.assertRaises(TreeDigestError):
            Manifest(entries=(entry, entry))

    def test_unsorted_entries_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest(
                entries=(
                    ManifestEntry(path="b", size=1, sha256=SHA_A),
                    ManifestEntry(path="a", size=1, sha256=SHA_A),
                )
            )


class TestBuildManifestHappyPath(TreeTestCase):
    def test_records_files_sorted_with_size_and_digest(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("a/x.txt", b"xray")
        manifest = build_manifest(self.root)
        self.assertEqual(
            [(e.path, e.size, e.sha256) for e in manifest.entries],
            [
                ("a/x.txt", 4, _sha(b"xray")),
                ("b.txt", 5, _sha(b"beta\n")),
            ],
        )

    def test_accepts_pathlike_and_str(self) -> None:
        self.write("f", b"1")
        self.assertEqual(build_manifest(self.root), build_manifest(str(self.root)))

    def test_empty_directory_gives_empty_manifest(self) -> None:
        self.assertEqual(build_manifest(self.root), Manifest(entries=()))

    def test_empty_subdirectories_are_ignored(self) -> None:
        (self.root / "empty" / "deeper").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root), Manifest(entries=()))

    def test_empty_file_recorded_with_zero_size(self) -> None:
        self.write("empty", b"")
        entry = build_manifest(self.root).entries[0]
        self.assertEqual((entry.size, entry.sha256), (0, _sha(b"")))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = os.urandom(3 * (1 << 16) + 17)
        self.write("big", data)
        entry = build_manifest(self.root).entries[0]
        self.assertEqual((entry.size, entry.sha256), (len(data), _sha(data)))

    def test_ordering_is_by_code_point_not_insertion(self) -> None:
        for name in ("z", "B", "a", "_m"):
            self.write(name, name.encode())
        paths = [e.path for e in build_manifest(self.root).entries]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(paths, ["B", "_m", "a", "z"])


class TestExclusions(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py", b"k")
        self.write("skip.pyc", b"s")
        self.write("cache/inner.py", b"i")
        self.write("cache/deep/x.txt", b"x")

    def paths(self, exclude: object) -> list[str]:
        return [e.path for e in build_manifest(self.root, exclude).entries]  # type: ignore[arg-type]

    def test_none_excludes_nothing(self) -> None:
        self.assertEqual(
            self.paths(None), ["cache/deep/x.txt", "cache/inner.py", "keep.py", "skip.pyc"]
        )

    def test_empty_list_excludes_nothing(self) -> None:
        self.assertEqual(self.paths([]), self.paths(None))

    def test_file_glob(self) -> None:
        self.assertNotIn("skip.pyc", self.paths(["*.pyc"]))

    def test_directory_pattern_prunes_subtree(self) -> None:
        self.assertNotIn("cache/deep/x.txt", self.paths(["cache"]))
        self.assertNotIn("cache/inner.py", self.paths(["cache"]))

    def test_tuple_accepted(self) -> None:
        self.assertEqual(self.paths(("*.pyc",)), self.paths(["*.pyc"]))

    def test_pattern_matches_full_relative_path(self) -> None:
        self.assertNotIn("cache/inner.py", self.paths(["cache/*.py"]))
        self.assertIn("keep.py", self.paths(["cache/*.py"]))

    def test_non_matching_pattern_keeps_everything(self) -> None:
        self.assertEqual(self.paths(["nomatch*"]), self.paths(None))

    def test_exclude_must_be_list_or_tuple(self) -> None:
        for bad in ("*.pyc", {"*.pyc"}, 3, b"*.pyc"):
            with self.subTest(exclude=bad), self.assertRaises(TypeError):
                build_manifest(self.root, bad)

    def test_pattern_must_be_str(self) -> None:
        for bad in ([["*.pyc"]], [None], [b"*.pyc"]):
            with self.subTest(exclude=bad), self.assertRaises(TypeError):
                build_manifest(self.root, bad)

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, [""])

    def test_pattern_with_newline_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, ["a\nb"])


class TestSymlinks(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("real.txt", b"r")
        self.target = Path(self.root.parent) / "outside.txt"
        self.target.write_bytes(b"o")

    def test_symlink_file_rejected(self) -> None:
        os.symlink(self.target, self.root / "link.txt")
        with self.assertRaises(SymlinkRejectedError):
            build_manifest(self.root)

    def test_symlink_directory_rejected(self) -> None:
        os.symlink(self.root.parent, self.root / "linkdir")
        with self.assertRaises(SymlinkRejectedError):
            build_manifest(self.root)

    def test_symlink_matching_exclusion_still_rejected(self) -> None:
        os.symlink(self.target, self.root / "skip.lnk")
        with self.assertRaises(SymlinkRejectedError):
            build_manifest(self.root, ["*.lnk"])

    def test_symlink_root_rejected(self) -> None:
        alias = Path(self.root.parent) / "alias"
        os.symlink(self.root, alias)
        with self.assertRaises(SymlinkRejectedError):
            build_manifest(alias)

    def test_symlink_error_is_tree_digest_error(self) -> None:
        self.assertTrue(issubclass(SymlinkRejectedError, TreeDigestError))

    def test_tree_digest_rejects_symlink(self) -> None:
        os.symlink(self.target, self.root / "link.txt")
        with self.assertRaises(SymlinkRejectedError):
            tree_digest(self.root)


@unittest.skipUnless(hasattr(os, "mkfifo"), "requires os.mkfifo")
class TestSpecialFiles(TreeTestCase):
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)


class TestRootValidation(TreeTestCase):
    def test_root_must_be_str_or_pathlike(self) -> None:
        for bad in (None, 1, b"/tmp", ["/tmp"]):
            with self.subTest(root=bad), self.assertRaises(TypeError):
                build_manifest(bad)

    def test_root_must_not_be_empty(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest("")

    def test_root_must_exist(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        self.write("file.txt", b"x")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "file.txt")


class TestTreeDigest(TreeTestCase):
    def test_digest_is_hex_sha256(self) -> None:
        digest = tree_digest(self.root)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())

    def test_digest_is_deterministic(self) -> None:
        self.write("a", b"1")
        self.write("d/b", b"2")
        self.assertEqual(tree_digest(self.root), tree_digest(self.root))

    def test_digest_independent_of_creation_order(self) -> None:
        other = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: _rm_tree(other))
        (other / "d").mkdir()
        (other / "d" / "b").write_bytes(b"2")
        (other / "a").write_bytes(b"1")
        self.write("a", b"1")
        self.write("d/b", b"2")
        self.assertEqual(tree_digest(self.root), tree_digest(other))

    def test_digest_changes_with_content(self) -> None:
        self.write("a", b"1")
        before = tree_digest(self.root)
        self.write("a", b"2")
        self.assertNotEqual(before, tree_digest(self.root))

    def test_digest_changes_with_path(self) -> None:
        self.write("a", b"1")
        before = tree_digest(self.root)
        (self.root / "a").rename(self.root / "b")
        self.assertNotEqual(before, tree_digest(self.root))

    def test_digest_matches_manifest_digest(self) -> None:
        self.write("a", b"1")
        self.assertEqual(tree_digest(self.root), manifest_digest(build_manifest(self.root)))

    def test_exclusion_changes_digest_to_match_pruned_tree(self) -> None:
        self.write("a", b"1")
        self.write("junk.tmp", b"x")
        pruned = tree_digest(self.root, ["*.tmp"])
        (self.root / "junk.tmp").unlink()
        self.assertEqual(pruned, tree_digest(self.root))

    def test_empty_tree_digest_is_stable(self) -> None:
        self.assertEqual(tree_digest(self.root), tree_digest(self.root))

    def test_names_are_part_of_digest(self) -> None:
        # Same contents under different names must not collide.
        self.write("ab", b"x")
        first = tree_digest(self.root)
        (self.root / "ab").rename(self.root / "ba")
        self.assertNotEqual(first, tree_digest(self.root))


class TestManifestDigest(unittest.TestCase):
    def test_empty_manifest_digest_is_header_only(self) -> None:
        expected = hashlib.sha256(f"# {MANIFEST_VERSION}\n".encode()).hexdigest()
        self.assertEqual(manifest_digest(Manifest(entries=())), expected)

    def test_canonical_text_form(self) -> None:
        manifest = Manifest(entries=(ManifestEntry(path="f", size=3, sha256=SHA_A),))
        text = f"# {MANIFEST_VERSION}\n{SHA_A} 3 f\n"
        self.assertEqual(manifest_digest(manifest), hashlib.sha256(text.encode()).hexdigest())

    def test_rejects_non_manifest(self) -> None:
        for bad in (None, (), [], "manifest", {"entries": ()}):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                manifest_digest(bad)

    def test_version_is_variant_tag(self) -> None:
        self.assertEqual(MANIFEST_VERSION, "d28c-186")


class TestDiffManifests(unittest.TestCase):
    def make(self, *items: tuple[str, int, str]) -> Manifest:
        return Manifest(
            entries=tuple(ManifestEntry(path=p, size=s, sha256=h) for p, s, h in items)
        )

    def test_identical(self) -> None:
        m = self.make(("a", 1, SHA_A))
        diff = diff_manifests(m, m)
        self.assertEqual(diff, ManifestDiff(added=(), removed=(), changed=()))
        self.assertTrue(diff.identical)

    def test_empty_manifests_identical(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).identical)

    def test_added(self) -> None:
        diff = diff_manifests(self.make(), self.make(("n", 1, SHA_A)))
        self.assertEqual(diff.added, ("n",))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_manifests(self.make(("o", 1, SHA_A)), self.make())
        self.assertEqual(diff.removed, ("o",))

    def test_changed_by_digest(self) -> None:
        diff = diff_manifests(self.make(("a", 1, SHA_A)), self.make(("a", 1, SHA_B)))
        self.assertEqual(diff.changed, ("a",))

    def test_changed_by_size_only(self) -> None:
        diff = diff_manifests(self.make(("a", 1, SHA_A)), self.make(("a", 2, SHA_A)))
        self.assertEqual(diff.changed, ("a",))

    def test_results_sorted(self) -> None:
        old = self.make(("c", 1, SHA_A), ("d", 1, SHA_A), ("e", 1, SHA_A))
        new = self.make(("a", 1, SHA_A), ("d", 1, SHA_B), ("f", 1, SHA_A))
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("a", "f"))
        self.assertEqual(diff.removed, ("c", "e"))
        self.assertEqual(diff.changed, ("d",))

    def test_rejects_non_manifest_arguments(self) -> None:
        m = self.make()
        for a, b in ((None, m), (m, None), ([], m), (m, "x")):
            with self.subTest(old=a, new=b), self.assertRaises(TypeError):
                diff_manifests(a, b)

    def test_diff_detects_tree_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").write_bytes(b"1")
            before = build_manifest(root)
            (root / "a").write_bytes(b"2")
            (root / "b").write_bytes(b"3")
            diff = diff_manifests(before, build_manifest(root))
            self.assertEqual(diff.changed, ("a",))
            self.assertEqual(diff.added, ("b",))
            self.assertEqual(diff.removed, ())


def _rm_tree(path: Path) -> None:
    for child in sorted(path.rglob("*"), reverse=True):
        if child.is_dir():
            child.rmdir()
        else:
            child.unlink()
    path.rmdir()


if __name__ == "__main__":
    unittest.main()
