import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_036 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()
HELLO_SHA = hashlib.sha256(b"hello").hexdigest()


def entry(path: str, data: bytes = b"hello") -> FileEntry:
    return FileEntry(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest())


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel_path: str, data: bytes = b"hello") -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = FileEntry(path="dir/a b.txt", size=5, sha256=HELLO_SHA)
        self.assertEqual(item.to_line(), f"{HELLO_SHA}  5  dir/a b.txt")

    def test_zero_size_boundary(self) -> None:
        self.assertEqual(FileEntry(path="e", size=0, sha256=EMPTY_SHA).size, 0)

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": "a\nb"},
            {"path": "a\\b"},
            {"path": "bad\udcff"},
            {"path": 3},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"sha256": HELLO_SHA.upper()},
            {"sha256": HELLO_SHA[:-1]},
            {"sha256": "g" * 64},
            {"sha256": None},
        ]
        for overrides in bad:
            kwargs = {"path": "a", "size": 5, "sha256": HELLO_SHA, **overrides}
            with self.subTest(kwargs=kwargs), self.assertRaises(TreeDigestError):
                FileEntry(**kwargs)


class TestTreeManifest(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = TreeManifest()
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.render(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_entries_are_sorted_and_digest_is_order_independent(self) -> None:
        first = TreeManifest((entry("b"), entry("a/z"), entry("a")))
        second = TreeManifest((entry("a"), entry("b"), entry("a/z")))
        self.assertEqual([item.path for item in first.entries], ["a", "a/z", "b"])
        self.assertEqual(first, second)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.digest, hashlib.sha256(first.render().encode("utf-8")).hexdigest())

    def test_digest_depends_on_content(self) -> None:
        self.assertNotEqual(TreeManifest((entry("a"),)).digest, TreeManifest((entry("a", b"x"),)).digest)

    def test_rejects_malformed_entries(self) -> None:
        for entries in ([entry("a")], (entry("a"), "a"), (entry("a"), entry("a", b"x"))):
            with self.subTest(entries=entries), self.assertRaises(TreeDigestError):
                TreeManifest(entries)


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        (self.root / "empty_sub").mkdir()
        self.assertEqual(build_manifest(self.root), TreeManifest())

    def test_hashes_nested_files_in_sorted_order(self) -> None:
        self.write("b.txt", b"")
        self.write("a/inner.txt")
        self.write("a/deeper/x.bin", b"\x00\xff")
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (entry("a/deeper/x.bin", b"\x00\xff"), entry("a/inner.txt"), entry("b.txt", b"")),
        )
        self.assertEqual(manifest, build_manifest(self.root))

    def test_large_file_spanning_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big", data)
        self.assertEqual(build_manifest(self.root).entries, (entry("big", data),))

    def test_digest_ignores_root_location_and_mtime(self) -> None:
        self.write("a.txt")
        with tempfile.TemporaryDirectory() as other:
            (Path(other) / "a.txt").write_bytes(b"hello")
            os.utime(Path(other) / "a.txt", (0, 0))
            self.assertEqual(build_manifest(self.root).digest, build_manifest(other).digest)

    def test_exclusions(self) -> None:
        self.write("keep.py")
        self.write("skip.pyc")
        self.write("pkg/mod.pyc")
        self.write("pkg/mod.py")
        self.write("build/out.txt")
        self.write("docs/build/keep.txt")
        manifest = build_manifest(self.root, exclude=["*.pyc", "build"])
        self.assertEqual([item.path for item in manifest.entries], ["keep.py", "pkg/mod.py"])
        manifest = build_manifest(self.root, exclude=("*.pyc", "build/*"))
        self.assertEqual(
            [item.path for item in manifest.entries],
            ["docs/build/keep.txt", "keep.py", "pkg/mod.py"],
        )

    def test_exclusions_are_case_sensitive(self) -> None:
        self.write("README.MD")
        self.assertEqual(len(build_manifest(self.root, exclude=["*.md"]).entries), 1)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_rejects_file_and_directory_symlinks(self) -> None:
        target = self.write("real/target.txt")
        (self.root / "link.txt").symlink_to(target)
        with self.assertRaisesRegex(TreeDigestError, "link.txt"):
            build_manifest(self.root)
        (self.root / "link.txt").unlink()
        (self.root / "dirlink").symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "dirlink"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_excluded_and_broken_symlinks(self) -> None:
        (self.root / "dangling").symlink_to(self.root / "missing")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)
        self.assertEqual(build_manifest(self.root, exclude=["dangling"]), TreeManifest())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_rejects_symlink_root(self) -> None:
        (self.root / "real").mkdir()
        (self.root / "alias").symlink_to(self.root / "real", target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root / "alias")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_rejects_invalid_arguments(self) -> None:
        file_path = self.write("file.txt")
        cases = [
            ((None,), {}),
            ((self.root / "missing",), {}),
            ((file_path,), {}),
            ((self.root,), {"exclude": "*.pyc"}),
            ((self.root,), {"exclude": 5}),
            ((self.root,), {"exclude": [""]}),
            ((self.root,), {"exclude": ["  "]}),
            ((self.root,), {"exclude": [None]}),
            ((self.root,), {"exclude": ["a\nb"]}),
        ]
        for args, kwargs in cases:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(TreeDigestError):
                build_manifest(*args, **kwargs)


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("a b/c  d.txt")
        self.write("z", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.render()), manifest)

    def test_empty_and_blank_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest())
        self.assertEqual(parse_manifest("\n\n"), TreeManifest())

    def test_unsorted_input_is_normalised(self) -> None:
        text = f"{HELLO_SHA}  5  b\n{HELLO_SHA}  5  a"
        self.assertEqual([item.path for item in parse_manifest(text).entries], ["a", "b"])

    def test_rejects_malformed_records(self) -> None:
        bad = [
            "garbage",
            f"{HELLO_SHA}  5",
            f"{HELLO_SHA} 5 a",
            f"{HELLO_SHA}  -5  a",
            f"{HELLO_SHA}  05  a",
            f"{HELLO_SHA}  five  a",
            f"{HELLO_SHA.upper()}  5  a",
            f"{HELLO_SHA}  5  /abs",
            f"{HELLO_SHA}  5  a\r",
            f"{HELLO_SHA}  5  a\n{HELLO_SHA}  5  a",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(f"{HELLO_SHA}  5  a\nbroken\n")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")


class TestDiffManifests(TreeTestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_manifests(TreeManifest(), TreeManifest()).is_empty)
        manifest = TreeManifest((entry("a"),))
        self.assertEqual(diff_manifests(manifest, manifest), ManifestDiff((), (), ()))

    def test_reports_sorted_changes(self) -> None:
        old = TreeManifest((entry("same"), entry("gone2"), entry("gone1"), entry("edit"), entry("grow")))
        new = TreeManifest((entry("same"), entry("new"), entry("edit", b"HELLO"), entry("grow", b"hello!")))
        result = diff_manifests(old, new)
        expected = ManifestDiff(added=("new",), removed=("gone1", "gone2"), changed=("edit", "grow"))
        self.assertEqual(result, expected)
        self.assertFalse(result.is_empty)

    def test_diff_of_real_trees(self) -> None:
        self.write("a.txt")
        self.write("b.txt")
        before = build_manifest(self.root)
        self.write("a.txt", b"changed")
        (self.root / "b.txt").unlink()
        self.write("c/d.txt")
        result = diff_manifests(before, build_manifest(self.root))
        self.assertEqual(result, ManifestDiff(added=("c/d.txt",), removed=("b.txt",), changed=("a.txt",)))

    def test_rejects_non_manifests(self) -> None:
        for args in ((TreeManifest(), None), ("", TreeManifest())):
            with self.subTest(args=args), self.assertRaises(TreeDigestError):
                diff_manifests(*args)


if __name__ == "__main__":
    unittest.main()
