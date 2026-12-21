import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.swarm_utils_snapshot_diff_verifier import (
    ADDED,
    MODIFIED,
    REMOVED,
    FileChange,
    SnapshotDiffError,
    SnapshotMismatchError,
    assert_snapshots_agree,
    diff_snapshots,
    is_allowed,
    normalize_path,
    normalize_snapshot,
    snapshot_directory,
    verify_snapshots,
)

A = "a" * 64
B = "b" * 64
C = "c" * 64

PUBLIC_REPO_BEFORE = {
    "README.md": A,
    "src/pkg/core.py": A,
    "src/pkg/util.py": B,
    "tests/test_core.py": C,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("./"), ".")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "  ", "/etc/passwd", "C:\\x", "../x", "src/../../x"):
            with self.subTest(bad=bad), self.assertRaises(SnapshotDiffError):
                normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SnapshotDiffError):
            normalize_path(3)  # type: ignore[arg-type]


class TestNormalizeSnapshot(unittest.TestCase):
    def test_normalizes_paths_and_lowercases_digests(self) -> None:
        self.assertEqual(
            normalize_snapshot({"./src\\a.py": "ABCDEF", "b.txt": " 0f "}),
            {"src/a.py": "abcdef", "b.txt": "0f"},
        )

    def test_equal_duplicate_spellings_are_merged(self) -> None:
        self.assertEqual(normalize_snapshot({"a.py": A, "./a.py": A.upper()}), {"a.py": A})

    def test_conflicting_duplicate_spellings_are_rejected(self) -> None:
        with self.assertRaises(SnapshotDiffError):
            normalize_snapshot({"a.py": A, "./a.py": B})

    def test_rejects_invalid_snapshots(self) -> None:
        cases = [
            ["a.py"],
            {"a.py": ""},
            {"a.py": "not-hex"},
            {"a.py": 12},
            {".": A},
            {"../a.py": A},
            {7: A},
        ]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(SnapshotDiffError):
                normalize_snapshot(bad)  # type: ignore[arg-type]

    def test_empty_snapshot_is_valid(self) -> None:
        self.assertEqual(normalize_snapshot({}), {})


class TestIsAllowed(unittest.TestCase):
    def test_entry_covers_its_subtree(self) -> None:
        self.assertTrue(is_allowed("src/pkg/a.py", ["src/pkg"]))
        self.assertTrue(is_allowed("src/pkg", ["src/pkg"]))
        self.assertFalse(is_allowed("src/pkgx/a.py", ["src/pkg"]))
        self.assertFalse(is_allowed("src", ["src/pkg"]))

    def test_root_allows_everything(self) -> None:
        self.assertTrue(is_allowed("any/deep/file.txt", ["."]))

    def test_globs_match_single_segments(self) -> None:
        self.assertTrue(is_allowed("tests/test_a.py", ["tests/test_*.py"]))
        self.assertFalse(is_allowed("tests/sub/test_a.py", ["tests/test_*.py"]))
        self.assertTrue(is_allowed("docs/v1/index.md", ["docs/v?"]))
        self.assertFalse(is_allowed("a/b.py", ["*.py"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_allowed("SRC/a.py", ["src"]))

    def test_no_entries_allows_nothing(self) -> None:
        self.assertFalse(is_allowed("a.py", []))

    def test_rejects_invalid_allowed_paths(self) -> None:
        for bad in ("src", None, ["../x"], [""], [5]):
            with self.subTest(bad=bad), self.assertRaises(SnapshotDiffError):
                is_allowed("a.py", bad)  # type: ignore[arg-type]


class TestDiffSnapshots(unittest.TestCase):
    def test_identical_snapshots_have_no_changes(self) -> None:
        self.assertEqual(diff_snapshots(PUBLIC_REPO_BEFORE, dict(PUBLIC_REPO_BEFORE)), ())

    def test_reports_added_removed_and_modified_sorted(self) -> None:
        after = dict(PUBLIC_REPO_BEFORE)
        del after["README.md"]
        after["src/pkg/core.py"] = B
        after["docs/new.md"] = C
        self.assertEqual(
            diff_snapshots(PUBLIC_REPO_BEFORE, after),
            (
                FileChange("README.md", REMOVED, A, None),
                FileChange("docs/new.md", ADDED, None, C),
                FileChange("src/pkg/core.py", MODIFIED, A, B),
            ),
        )

    def test_digest_case_and_path_spelling_do_not_count_as_changes(self) -> None:
        self.assertEqual(diff_snapshots({"src/a.py": A}, {"./src\\a.py": A.upper()}), ())


class TestVerifySnapshots(unittest.TestCase):
    def test_changes_inside_allowed_paths_pass(self) -> None:
        after = dict(PUBLIC_REPO_BEFORE)
        after["src/pkg/core.py"] = C
        after["src/pkg/new.py"] = A
        verdict = verify_snapshots(PUBLIC_REPO_BEFORE, after, ["src/pkg"])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.violations, ())
        self.assertEqual(
            [change.path for change in verdict.allowed_changes],
            ["src/pkg/core.py", "src/pkg/new.py"],
        )
        self.assertEqual(verdict.unchanged_checked, 2)

    def test_changes_outside_allowed_paths_are_violations(self) -> None:
        after = dict(PUBLIC_REPO_BEFORE)
        after["README.md"] = B
        del after["tests/test_core.py"]
        after["src/pkg/util.py"] = C
        verdict = verify_snapshots(PUBLIC_REPO_BEFORE, after, ["src/pkg/util.py"])
        self.assertFalse(verdict.ok)
        self.assertEqual(
            verdict.violations,
            (
                FileChange("README.md", MODIFIED, A, B),
                FileChange("tests/test_core.py", REMOVED, C, None),
            ),
        )
        self.assertEqual(verdict.allowed_changes, (FileChange("src/pkg/util.py", MODIFIED, B, C),))
        self.assertEqual(verdict.unchanged_checked, 1)

    def test_added_file_outside_allowed_paths_is_a_violation(self) -> None:
        after = dict(PUBLIC_REPO_BEFORE, **{"secrets.env": A})
        verdict = verify_snapshots(PUBLIC_REPO_BEFORE, after, ["src"])
        self.assertEqual(verdict.violations, (FileChange("secrets.env", ADDED, None, A),))

    def test_no_allowed_paths_means_everything_must_match(self) -> None:
        verdict = verify_snapshots(PUBLIC_REPO_BEFORE, dict(PUBLIC_REPO_BEFORE))
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.unchanged_checked, 4)

    def test_empty_snapshots_pass(self) -> None:
        verdict = verify_snapshots({}, {})
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.unchanged_checked, 0)

    def test_render_is_deterministic(self) -> None:
        after = dict(PUBLIC_REPO_BEFORE)
        after["tests/test_core.py"] = A
        after["README.md"] = B
        first = verify_snapshots(PUBLIC_REPO_BEFORE, after, ["src"]).render()
        reordered = dict(reversed(list(after.items())))
        second = verify_snapshots(PUBLIC_REPO_BEFORE, reordered, ["src"]).render()
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            "Graded snapshot check: FAIL\n"
            "unchanged files checked: 0\n"
            "allowed changes: 0\n"
            "violations: 2\n"
            "  modified README.md\n"
            "  modified tests/test_core.py",
        )

    def test_render_pass(self) -> None:
        report = verify_snapshots({"a.py": A}, {"a.py": A}).render()
        self.assertTrue(report.startswith("Graded snapshot check: PASS\n"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(SnapshotDiffError):
            verify_snapshots(None, {})  # type: ignore[arg-type]
        with self.assertRaises(SnapshotDiffError):
            verify_snapshots({}, {}, "src")
        with self.assertRaises(SnapshotDiffError):
            verify_snapshots({"a.py": "zz"}, {})


class TestAssertSnapshotsAgree(unittest.TestCase):
    def test_returns_verdict_when_ok(self) -> None:
        verdict = assert_snapshots_agree({"a.py": A}, {"a.py": B}, ["a.py"])
        self.assertTrue(verdict.ok)

    def test_raises_with_verdict_on_violation(self) -> None:
        with self.assertRaises(SnapshotMismatchError) as caught:
            assert_snapshots_agree({"a.py": A}, {"a.py": B})
        self.assertEqual(caught.exception.verdict.violations[0].path, "a.py")
        self.assertIn("modified a.py", str(caught.exception))
        self.assertIsInstance(caught.exception, SnapshotDiffError)


class TestSnapshotDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "src" / "pkg").mkdir(parents=True)
        (self.root / ".git").mkdir()
        (self.root / "README.md").write_bytes(b"private repo\n")
        (self.root / "src" / "pkg" / "core.py").write_bytes(b"x = 1\n")
        (self.root / ".git" / "HEAD").write_bytes(b"ref\n")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_hashes_all_files_with_posix_paths(self) -> None:
        self.assertEqual(
            snapshot_directory(self.root),
            {
                ".git/HEAD": _sha256(b"ref\n"),
                "README.md": _sha256(b"private repo\n"),
                "src/pkg/core.py": _sha256(b"x = 1\n"),
            },
        )

    def test_exclude_skips_subtrees(self) -> None:
        snapshot = snapshot_directory(self.root, exclude=[".git"])
        self.assertEqual(sorted(snapshot), ["README.md", "src/pkg/core.py"])

    def test_alternate_algorithm(self) -> None:
        snapshot = snapshot_directory(self.root, algorithm="md5", exclude=[".git", "src"])
        self.assertEqual(snapshot, {"README.md": hashlib.md5(b"private repo\n").hexdigest()})

    def test_end_to_end_verification(self) -> None:
        before = snapshot_directory(self.root, exclude=[".git"])
        (self.root / "src" / "pkg" / "core.py").write_bytes(b"x = 2\n")
        after = snapshot_directory(self.root, exclude=[".git"])
        self.assertTrue(verify_snapshots(before, after, ["src"]).ok)
        (self.root / "README.md").write_bytes(b"edited\n")
        after = snapshot_directory(self.root, exclude=[".git"])
        verdict = verify_snapshots(before, after, ["src"])
        self.assertEqual([change.path for change in verdict.violations], ["README.md"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_hashed_by_target_not_followed(self) -> None:
        try:
            os.symlink("src", self.root / "link_dir")
            os.symlink("README.md", self.root / "link_file")
        except OSError:
            self.skipTest("cannot create symlinks")
        snapshot = snapshot_directory(self.root, exclude=[".git"])
        self.assertEqual(snapshot["link_dir"], _sha256(b"src"))
        self.assertEqual(snapshot["link_file"], _sha256(b"README.md"))
        self.assertNotIn("link_dir/pkg/core.py", snapshot)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(SnapshotDiffError):
            snapshot_directory(self.root / "missing")
        with self.assertRaises(SnapshotDiffError):
            snapshot_directory(self.root / "README.md")
        with self.assertRaises(SnapshotDiffError):
            snapshot_directory(self.root, algorithm="no-such-hash")
        with self.assertRaises(SnapshotDiffError):
            snapshot_directory(self.root, algorithm="shake_128")
        with self.assertRaises(SnapshotDiffError):
            snapshot_directory(self.root, exclude=["../x"])


if __name__ == "__main__":
    unittest.main()
