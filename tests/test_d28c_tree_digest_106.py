import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_106 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    is_excluded,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        entry = FileEntry("a/b c.txt", 3, sha(b"abc"))
        self.assertEqual(entry.to_line(), f"{sha(b'abc')} 3 a/b c.txt")

    def test_zero_size_is_allowed(self) -> None:
        self.assertEqual(FileEntry("empty", 0, EMPTY_SHA).size, 0)

    def test_is_frozen(self) -> None:
        entry = FileEntry("a", 0, EMPTY_SHA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.size = 1  # type: ignore[misc]

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", None, 7):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                FileEntry(bad, 0, EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_invalid_sizes(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                FileEntry("a", bad, EMPTY_SHA)  # type: ignore[arg-type]

    def test_rejects_invalid_hashes(self) -> None:
        for bad in ("", "0" * 63, "0" * 65, EMPTY_SHA.upper(), "g" * 64, None):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                FileEntry("a", 0, bad)  # type: ignore[arg-type]


class TestTreeManifest(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = TreeManifest()
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)
        self.assertEqual(manifest.total_size, 0)

    def test_entries_are_sorted_regardless_of_input_order(self) -> None:
        b = FileEntry("b", 1, sha(b"b"))
        a = FileEntry("a", 2, sha(b"aa"))
        first = TreeManifest((b, a))
        second = TreeManifest([a, b])
        self.assertEqual(first.entries, (a, b))
        self.assertEqual(first, second)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.total_size, 3)

    def test_text_and_digest_are_canonical(self) -> None:
        manifest = TreeManifest((FileEntry("x", 1, sha(b"x")),))
        expected = f"{sha(b'x')} 1 x\n"
        self.assertEqual(manifest.to_text(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode()))

    def test_rejects_duplicates_and_bad_entries(self) -> None:
        entry = FileEntry("a", 0, EMPTY_SHA)
        with self.assertRaises(TreeDigestError):
            TreeManifest((entry, FileEntry("a", 1, sha(b"a"))))
        for bad in (("a",), "abc", 5, (None,)):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                TreeManifest(bad)  # type: ignore[arg-type]


class TestIsExcluded(unittest.TestCase):
    def test_name_patterns_match_last_segment(self) -> None:
        self.assertTrue(is_excluded("src/pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_excluded("a/__pycache__", ["__pycache__"]))
        self.assertFalse(is_excluded("src/pkg/mod.py", ["*.pyc"]))

    def test_path_patterns_match_whole_path(self) -> None:
        self.assertTrue(is_excluded("build/out/x.o", ["build/*"]))
        self.assertFalse(is_excluded("src/build/x.o", ["build/*"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_excluded("README.MD", ["*.md"]))

    def test_no_patterns_excludes_nothing(self) -> None:
        self.assertFalse(is_excluded("a", ()))

    def test_rejects_invalid_patterns(self) -> None:
        for bad in ("*.pyc", [""], ["  "], [None], 3):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                is_excluded("a", bad)  # type: ignore[arg-type]


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_hashes_nested_files_in_sorted_order(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.bin", b"")
        self.write("a/y/deep.txt", b"deep")
        (self.root / "empty_dir").mkdir()
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a/y/deep.txt", 4, sha(b"deep")),
                FileEntry("a/z.bin", 0, EMPTY_SHA),
                FileEntry("b.txt", 3, sha(b"bee")),
            ),
        )

    def test_large_file_spanning_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_digest_is_independent_of_root_location(self) -> None:
        self.write("f", b"same")
        other = self.root.parent / "other"
        (other / "sub").mkdir(parents=True)
        (other / "sub" / "f").write_bytes(b"same")
        self.assertEqual(build_manifest(self.root).digest, build_manifest(other / "sub").digest)

    def test_exclusions_skip_files_and_prune_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("node_modules/pkg/index.js", b"js")
        self.write("build/out.o", b"o")
        self.write("src/build/kept.o", b"o")
        manifest = build_manifest(self.root, exclude=["*.pyc", "node_modules", "build/*"])
        self.assertEqual(
            [entry.path for entry in manifest.entries], ["keep.py", "src/build/kept.o"]
        )

    def test_rejects_symlinks(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "link.txt"):
            build_manifest(self.root)

    def test_rejects_directory_symlinks(self) -> None:
        self.write("d/x", b"x")
        os.symlink(self.root / "d", self.root / "dlink", target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_excluded_symlink_is_ignored(self) -> None:
        target = self.write("real.txt", b"r")
        os.symlink(target, self.root / "link.txt")
        manifest = build_manifest(self.root, exclude=["link.txt"])
        self.assertEqual([entry.path for entry in manifest.entries], ["real.txt"])

    def test_rejects_symlinked_root(self) -> None:
        link = self.root.parent / "root_link"
        os.symlink(self.root, link, target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported"):
            build_manifest(self.root)

    def test_rejects_invalid_roots_and_patterns(self) -> None:
        file_path = self.write("f", b"")
        for bad in (file_path, self.root / "missing"):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_manifest(bad)
        with self.assertRaises(TreeDigestError):
            build_manifest(None)  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude="*.pyc")


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("a b/c.txt", b"spaced")
        self.write("z", b"z")
        manifest = build_manifest(self.root)
        parsed = parse_manifest(manifest.to_text())
        self.assertEqual(parsed, manifest)
        self.assertEqual(parsed.digest, manifest.digest)

    def test_round_trip_keeps_unusual_line_break_characters_in_paths(self) -> None:
        line_separator = chr(0x2028)
        manifest = TreeManifest(
            (
                FileEntry("form\x0cfeed", 0, EMPTY_SHA),
                FileEntry(f"line{line_separator}sep", 0, EMPTY_SHA),
            )
        )
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest())

    def test_rejects_malformed_records(self) -> None:
        good = f"{EMPTY_SHA} 0 a\n"
        cases = {
            "missing newline": good.rstrip("\n"),
            "too few fields": f"{EMPTY_SHA} 0\n",
            "blank line": f"{good}\n",
            "negative size": f"{EMPTY_SHA} -1 a\n",
            "non-decimal size": f"{EMPTY_SHA} 0x1 a\n",
            "leading zero": f"{EMPTY_SHA} 01 a\n",
            "unicode digit": f"{EMPTY_SHA} {chr(0x0661)} a\n",
            "bad hash": "abc 0 a\n",
            "bad path": f"{EMPTY_SHA} 0 /a\n",
            "duplicate": good + good,
        }
        for label, text in cases.items():
            with self.subTest(label=label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA} 0 a\nbroken\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]


class TestDiffManifests(unittest.TestCase):
    def test_identical_manifests(self) -> None:
        manifest = TreeManifest((FileEntry("a", 0, EMPTY_SHA),))
        diff = diff_manifests(manifest, manifest)
        self.assertEqual(diff, ManifestDiff())
        self.assertTrue(diff.is_empty)
        self.assertTrue(diff_manifests(TreeManifest(), TreeManifest()).is_empty)

    def test_reports_sorted_added_removed_and_changed(self) -> None:
        old = TreeManifest(
            (
                FileEntry("keep", 1, sha(b"k")),
                FileEntry("gone", 1, sha(b"g")),
                FileEntry("edit", 1, sha(b"1")),
                FileEntry("grow", 1, sha(b"s")),
            )
        )
        new = TreeManifest(
            (
                FileEntry("keep", 1, sha(b"k")),
                FileEntry("edit", 1, sha(b"2")),
                FileEntry("grow", 2, sha(b"s")),
                FileEntry("new_b", 0, EMPTY_SHA),
                FileEntry("new_a", 0, EMPTY_SHA),
            )
        )
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("new_a", "new_b"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.changed, ("edit", "grow"))
        self.assertFalse(diff.is_empty)

    def test_from_and_to_empty(self) -> None:
        manifest = TreeManifest((FileEntry("a", 0, EMPTY_SHA),))
        self.assertEqual(diff_manifests(TreeManifest(), manifest).added, ("a",))
        self.assertEqual(diff_manifests(manifest, TreeManifest()).removed, ("a",))

    def test_rejects_non_manifests(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(TreeManifest(), "a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
