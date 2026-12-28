import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_060 import (
    Change,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    Rename,
    build_index,
    check_modes,
    diff_indexes,
    hash_file,
    index_digest,
    index_directory,
    is_ignored,
    normalize_path,
    parse_canonical,
)


def sha(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


def entry(path: str, content: str = "x", mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha(content), len(content), mode)


def record(path: str = "a.txt", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {"path": path, "sha256": sha("x"), "size": 1, "mode": 0o644}
    base.update(overrides)
    return base


class TestNormalizePath(unittest.TestCase):
    def test_accepts_relative_posix_paths(self) -> None:
        self.assertEqual(normalize_path("src/a.py"), "src/a.py")
        self.assertEqual(normalize_path("././src/a.py"), "src/a.py")
        self.assertEqual(normalize_path("..hidden"), "..hidden")

    def test_rejects_malformed_paths(self) -> None:
        for path in ("", "/abs", "a\\b", "a//b", "a/", "./", ".", "a/../b", "a/./b", "a\nb", "a\x00b", 7, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                normalize_path(path)


class TestFileEntry(unittest.TestCase):
    def test_canonical_line(self) -> None:
        self.assertEqual(entry("bin/run", "", 0o755).canonical_line(), f"{sha('')} 0755 0 bin/run")

    def test_boundary_values(self) -> None:
        self.assertEqual(FileEntry("a", sha(""), 0, 0).mode, 0)
        self.assertEqual(FileEntry("a", sha(""), 0, 0o7777).mode, 0o7777)
        self.assertEqual(FileEntry("./a", sha(""), 0, 0).path, "a")

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"sha256": "A" * 64},
            {"sha256": "0" * 63},
            {"sha256": None},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": 0o10000},
            {"mode": -1},
            {"mode": "644"},
        ]
        for overrides in cases:
            fields = {"path": "a", "sha256": sha(""), "size": 0, "mode": 0o644, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(DigestIndexError):
                FileEntry(**fields)


class TestIsIgnored(unittest.TestCase):
    def test_segment_and_path_patterns(self) -> None:
        patterns = ["*.pyc", "__pycache__", "build/*"]
        self.assertTrue(is_ignored("pkg/mod.pyc", patterns))
        self.assertTrue(is_ignored("pkg/__pycache__/mod.py", patterns))
        self.assertTrue(is_ignored("build/out/a.bin", patterns))
        self.assertFalse(is_ignored("src/build/a.bin", patterns))
        self.assertFalse(is_ignored("pkg/mod.py", patterns))
        self.assertFalse(is_ignored("pkg/MOD.PYC", patterns))

    def test_no_patterns_ignores_nothing(self) -> None:
        self.assertFalse(is_ignored("a.txt", []))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", [""], ["  "], [3]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a.txt", patterns)


class TestBuildIndex(unittest.TestCase):
    def test_sorts_and_filters(self) -> None:
        index = build_index([record("b.txt"), record("a.txt"), record("c.log"), entry("d/e.txt")], ignore=["*.log"])
        self.assertEqual(index.paths(), ("a.txt", "b.txt", "d/e.txt"))
        self.assertEqual(len(index), 3)
        self.assertEqual(index.get("./a.txt"), FileEntry("a.txt", sha("x"), 1, 0o644))
        self.assertIsNone(index.get("missing.txt"))

    def test_empty_input(self) -> None:
        index = build_index([])
        self.assertEqual(index, DigestIndex())
        self.assertEqual(index.to_canonical(), "")
        self.assertEqual(index_digest(index), sha(""))

    def test_order_independent(self) -> None:
        records = [record("b"), record("a"), record("c")]
        self.assertEqual(build_index(records), build_index(list(reversed(records))))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [record("a"), record("./a")],
            [{"path": "a", "sha256": sha("x"), "size": 1}],
            [record("a", extra=1)],
            [["a", sha("x"), 1, 0o644]],
            [record("a", size="1")],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_rejects_non_iterable_records(self) -> None:
        for records in ("a.txt", record("a")):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_index_rejects_foreign_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a.txt",))


class TestCanonical(unittest.TestCase):
    def test_round_trip_and_digest(self) -> None:
        index = build_index([entry("z", "1", 0o755), entry("a/b", "22")])
        text = index.to_canonical()
        self.assertEqual(text, f"{sha('22')} 0644 2 a/b\n{sha('1')} 0755 1 z\n")
        self.assertEqual(parse_canonical(text), index)
        self.assertEqual(index_digest(index), sha(text))
        self.assertEqual(parse_canonical(""), DigestIndex())

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            index_digest(build_index([entry("a", mode=0o644)])),
            index_digest(build_index([entry("a", mode=0o755)])),
        )

    def test_paths_with_spaces(self) -> None:
        index = build_index([entry("dir name/file name.txt")])
        self.assertEqual(parse_canonical(index.to_canonical()), index)

    def test_rejects_malformed_text(self) -> None:
        good = entry("a").canonical_line()
        cases = [
            good,
            good + "\n\n",
            "nonsense\n",
            f"{sha('x')} 644 1 a\n",
            f"{sha('x')} 0644 01 a\n",
            f"{sha('x')} 0644 1 /abs\n",
            f"{sha('x')} 0644 1 ./a\n",
            entry("b").canonical_line() + "\n" + good + "\n",
            good + "\n" + good + "\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_canonical(text)

    def test_error_names_line(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_canonical(entry("a").canonical_line() + "\nbad\n")

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(b"")
        with self.assertRaises(DigestIndexError):
            index_digest([])


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes(self) -> None:
        index = build_index([entry("b", mode=0o777), entry("a", mode=0o644), entry("c", mode=0o4755)])
        self.assertEqual(check_modes(index, [0o644, 0o755]), (index.get("b"), index.get("c")))
        self.assertEqual(check_modes(index, {0o644, 0o777, 0o4755}), ())
        self.assertEqual(check_modes(DigestIndex(), [0o644]), ())

    def test_rejects_bad_allowed_modes(self) -> None:
        for allowed in ([], [0o10000], [True], ["644"]):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed)
        with self.assertRaises(DigestIndexError):
            check_modes([], [0o644])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = build_index([entry("a")])
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_classifies_changes(self) -> None:
        old = build_index([entry("keep"), entry("edit", "1"), entry("chmod", "2"), entry("gone", "3")])
        new = build_index(
            [entry("keep"), entry("edit", "11", 0o755), entry("chmod", "2", 0o755), entry("fresh", "4")]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (new.get("fresh"),))
        self.assertEqual(diff.removed, (old.get("gone"),))
        self.assertEqual(diff.modified, (Change(old.get("edit"), new.get("edit")),))
        self.assertEqual(diff.mode_changed, (Change(old.get("chmod"), new.get("chmod")),))
        self.assertEqual(diff.modified[0].path, "edit")
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_pairs_renames_in_path_order(self) -> None:
        old = build_index([entry("old/b", "same"), entry("old/a", "same"), entry("old/c", "same"), entry("x", "u")])
        new = build_index([entry("new/b", "same", 0o755), entry("new/a", "same"), entry("y", "v")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename(old.get("old/a"), new.get("new/a")), Rename(old.get("old/b"), new.get("new/b"))),
        )
        self.assertEqual([rename.mode_changed for rename in diff.renamed], [False, True])
        self.assertEqual(diff.removed, (old.get("old/c"), old.get("x")))
        self.assertEqual(diff.added, (new.get("y"),))

    def test_rename_detection_can_be_disabled(self) -> None:
        old = build_index([entry("a", "same")])
        new = build_index([entry("b", "same")])
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (new.entries, old.entries, ()))

    def test_is_deterministic(self) -> None:
        old = build_index([entry(f"o{i}", "same") for i in range(5)])
        new = build_index([entry(f"n{i}", "same") for i in reversed(range(3))])
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        self.assertEqual([r.old.path for r in diff_indexes(old, new).renamed], ["o0", "o1", "o2"])

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)


class TestIndexDirectory(unittest.TestCase):
    def test_indexes_tree_with_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "a.py").write_bytes(b"print(1)\n")
            (root / "src" / "a.pyc").write_bytes(b"\x00")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.py").write_bytes(b"")
            (root / "run.sh").write_bytes(b"#!/bin/sh\n")
            os.chmod(root / "src" / "a.py", 0o644)
            os.chmod(root / "run.sh", 0o755)
            index = index_directory(root, ignore=["*.pyc", "__pycache__"])
            self.assertEqual(index.paths(), ("run.sh", "src/a.py"))
            self.assertEqual(index.get("src/a.py"), FileEntry("src/a.py", sha("print(1)\n"), 9, 0o644))
            self.assertEqual(index.get("run.sh").mode, 0o755)
            self.assertEqual(hash_file(root / "run.sh"), sha("#!/bin/sh\n"))
            self.assertEqual(index_directory(root, ignore=["*.pyc", "__pycache__"]), index)

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(index_directory(tmp), DigestIndex())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real").write_bytes(b"data")
            (root / "dir").mkdir()
            (root / "dir" / "inner").write_bytes(b"")
            os.symlink(root / "real", root / "link")
            os.symlink(root / "dir", root / "dirlink")
            self.assertEqual(index_directory(root).paths(), ("dir/inner", "real"))

    def test_rejects_missing_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                index_directory(Path(tmp) / "missing")


if __name__ == "__main__":
    unittest.main()
