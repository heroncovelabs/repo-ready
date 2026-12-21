import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready import harness_eval_worktree_patch_applier as applier
from repo_ready.harness_eval_worktree_patch_applier import (
    PatchError,
    apply_patch,
    check_patch,
    evaluate_patch,
    format_report,
    parse_patch,
    validate_path,
)
from repo_ready.pr_autofix_patcher import render_file_diff


def modify(path: str = "a.txt", old: str = "one", new: str = "two") -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n"


def add(path: str, mode: str = "100644") -> str:
    return (
        f"diff --git a/{path} b/{path}\nnew file mode {mode}\n"
        f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+hello\n"
    )


def rename(old: str, new: str) -> str:
    return f"diff --git a/{old} b/{new}\nsimilarity index 100%\nrename from {old}\nrename to {new}\n"


class WorktreeCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        self.write("a.txt", "one\n")

    def write(self, path: str, text: str) -> Path:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
        return target

    def read(self, path: str) -> str:
        return (self.root / path).read_bytes().decode("utf-8")

    def snapshot(self) -> dict:
        return {
            p.relative_to(self.base).as_posix(): p.read_bytes() if p.is_file() else None
            for p in sorted(self.base.rglob("*"))
        }

    def assertRejected(self, patch, code: str) -> None:
        before = self.snapshot()
        with self.assertRaises(PatchError) as ctx:
            apply_patch(self.root, patch)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        self.assertEqual(self.snapshot(), before)


class TestApply(WorktreeCase):
    def test_modify_from_str_and_bytes(self) -> None:
        self.assertEqual(apply_patch(self.root, modify()), ("a.txt",))
        self.assertEqual(self.read("a.txt"), "two\n")
        apply_patch(self.root, modify(old="two", new="one").encode())
        self.assertEqual(self.read("a.txt"), "one\n")

    def test_multiple_hunks(self) -> None:
        old = "".join(f"line {n}\n" for n in range(30))
        new = old.replace("line 2\n", "x\ny\n").replace("line 20\n", "").replace("line 29\n", "z\n")
        self.write("m.txt", old)
        apply_patch(self.root, render_file_diff("m.txt", old, new))
        self.assertEqual(self.read("m.txt"), new)

    def test_line_endings_and_missing_final_newline(self) -> None:
        cases = (("a\r\nb\r\n", "a\r\nc\r\n"), ("a\nb", "a\nc"), ("a\n", "a"), ("a", "a\n"), ("x\x0c\ry\n", "z\n"))
        for old, new in cases:
            with self.subTest(old=old, new=new):
                # Build with split("\n") semantics, as git does.
                patch = self.diff(old, new)
                self.write("e.txt", old)
                apply_patch(self.root, patch)
                self.assertEqual(self.read("e.txt"), new)

    @staticmethod
    def diff(old: str, new: str) -> str:
        def side(tag: str, text: str) -> tuple[int, str]:
            parts = text.split("\n")
            tail = parts.pop()
            body = "".join(f"{tag}{part}\n" for part in parts)
            if tail:
                body += f"{tag}{tail}\n\\ No newline at end of file\n"
            return len(parts) + bool(tail), body

        (old_count, old_body), (new_count, new_body) = side("-", old), side("+", new)
        return (
            "diff --git a/e.txt b/e.txt\n--- a/e.txt\n+++ b/e.txt\n"
            f"@@ -1,{old_count} +1,{new_count} @@\n{old_body}{new_body}"
        )

    def test_add_nested_and_executable(self) -> None:
        apply_patch(self.root, add("new/dir/f.sh", "100755"))
        self.assertEqual(self.read("new/dir/f.sh"), "hello\n")
        self.assertTrue((self.root / "new/dir/f.sh").stat().st_mode & stat.S_IXUSR)

    def test_add_and_delete_empty_file(self) -> None:
        apply_patch(self.root, "diff --git a/e b/e\nnew file mode 100644\nindex 0000000..e69de29\n")
        self.assertEqual(self.read("e"), "")
        apply_patch(self.root, "diff --git a/e b/e\ndeleted file mode 100644\nindex e69de29..0000000\n")
        self.assertFalse((self.root / "e").exists())

    def test_delete_prunes_empty_directories(self) -> None:
        self.write("d/e/f.txt", "bye\n")
        patch = (
            "diff --git a/d/e/f.txt b/d/e/f.txt\ndeleted file mode 100644\n"
            "--- a/d/e/f.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-bye\n"
        )
        apply_patch(self.root, patch)
        self.assertFalse((self.root / "d").exists())
        self.assertTrue(self.root.is_dir())

    def test_rename_and_mode_change(self) -> None:
        self.assertEqual(apply_patch(self.root, rename("a.txt", "sub/b.txt")), ("a.txt", "sub/b.txt"))
        self.assertEqual(self.read("sub/b.txt"), "one\n")
        self.assertFalse((self.root / "a.txt").exists())
        apply_patch(self.root, "diff --git a/sub/b.txt b/sub/b.txt\nold mode 100644\nnew mode 100755\n")
        self.assertTrue((self.root / "sub/b.txt").stat().st_mode & stat.S_IXUSR)

    def test_spaces_and_quoted_names(self) -> None:
        self.write("my file.txt", "one\n")
        patch = modify("my file.txt").replace("--- a/my file.txt", "--- a/my file.txt\t")
        apply_patch(self.root, patch.replace("+++ b/my file.txt", "+++ b/my file.txt\t"))
        self.assertEqual(self.read("my file.txt"), "two\n")
        self.write("é.txt", "one\n")
        quoted = (
            'diff --git "a/\\303\\251.txt" "b/\\303\\251.txt"\n--- "a/\\303\\251.txt"\n'
            '+++ "b/\\303\\251.txt"\n@@ -1 +1 @@\n-one\n+two\n'
        )
        apply_patch(self.root, quoted)
        self.assertEqual(self.read("é.txt"), "two\n")

    def test_check_patch_writes_nothing(self) -> None:
        before = self.snapshot()
        self.assertEqual(check_patch(self.root, modify() + add("n")), ("a.txt", "n"))
        self.assertEqual(self.snapshot(), before)

    def test_hard_link_outside_is_not_modified(self) -> None:
        outside = self.base / "outside.txt"
        os.link(self.root / "a.txt", outside)
        apply_patch(self.root, modify())
        self.assertEqual(outside.read_text(), "one\n")

    def test_missing_root(self) -> None:
        with self.assertRaises(NotADirectoryError):
            apply_patch(self.base / "missing", modify())


class TestPathSafety(WorktreeCase):
    BAD = (
        "../x", "a/../../x", "/etc/passwd", "a//b", "./a", "a/.", "C:/x", "a\\b", "a/", "",
        ".git/config", "sub/.GIT/hooks/x", ".git./x", "git~1/x", ".git::$INDEX_ALLOCATION/x",
        ".g\u200cit/x", "a\tb", "a\rb", "n" * 256,
    )

    def test_validate_path(self) -> None:
        for bad in self.BAD:
            with self.subTest(bad=bad), self.assertRaises(PatchError) as ctx:
                validate_path(bad)
            self.assertEqual(ctx.exception.code, "path")
        for good in (".gitignore", ".github/x.yml", "a..b", "my file", "é/ü.py"):
            self.assertEqual(validate_path(good), good)

    def test_traversal_in_every_position(self) -> None:
        patches = (
            add("../evil"),
            add("sub/../../evil"),
            modify("../a.txt"),
            rename("a.txt", "../evil"),
            rename("../evil", "b"),
            modify().replace("+++ b/a.txt", "+++ b/../evil"),
            modify().replace("--- a/a.txt", "--- /etc/passwd"),
            'diff --git "a/\\056\\056/x" "b/\\056\\056/x"\nnew file mode 100644\n',
            add(".git/hooks/pre-commit", "100755"),
        )
        for patch in patches:
            with self.subTest(patch=patch):
                self.assertRejected(patch, "path")

    def test_one_bad_file_blocks_the_whole_patch(self) -> None:
        self.assertRejected(modify() + add("../evil"), "path")

    def test_disagreeing_headers(self) -> None:
        self.assertRejected(modify().replace("+++ b/a.txt", "+++ b/other"), "path")
        self.assertRejected(modify().replace("diff --git a/a.txt b/a.txt", "diff --git a/a.txt b/z"), "path")
        self.assertRejected(rename("a.txt", "b").replace("rename to b", "rename to c"), "path")

    def test_duplicate_and_overlapping_paths(self) -> None:
        for patch in (modify() + modify(), add("n") + add("N"), add("d") + add("d/f"), modify() + rename("a.txt", "b")):
            with self.subTest(patch=patch):
                self.assertRejected(patch, "path")


class TestSymlinks(WorktreeCase):
    def test_symlink_modes_are_rejected(self) -> None:
        patches = (
            add("link", "120000"),
            "diff --git a/a.txt b/a.txt\nold mode 100644\nnew mode 120000\n",
            "diff --git a/a.txt b/a.txt\ndeleted file mode 120000\n",
            modify().replace("--- a", "index 1111111..2222222 120000\n--- a"),
        )
        for patch in patches:
            with self.subTest(patch=patch):
                self.assertRejected(patch, "symlink")

    def test_submodule_and_unknown_modes(self) -> None:
        for mode in ("160000", "100777", "0"):
            with self.subTest(mode=mode):
                self.assertRejected(add("m", mode), "mode")

    def symlink(self, name: str, target: Path) -> None:
        try:
            os.symlink(target, self.root / name)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")

    def test_symlinked_directory_cannot_escape(self) -> None:
        outside = self.base / "outside"
        outside.mkdir()
        self.symlink("out", outside)
        self.assertRejected(add("out/evil"), "symlink")
        self.assertRejected(rename("a.txt", "out/evil"), "symlink")
        self.assertEqual(list(outside.iterdir()), [])

    def test_symlinked_and_dangling_targets(self) -> None:
        victim = self.base / "victim.txt"
        victim.write_text("one\n")
        self.symlink("link", victim)
        self.symlink("dangling", self.base / "nowhere")
        self.assertRejected(modify("link"), "symlink")
        self.assertRejected(add("dangling"), "symlink")


class TestBinaryAndCorruption(WorktreeCase):
    def test_binary_patches(self) -> None:
        header = "diff --git a/b.bin b/b.bin\nnew file mode 100644\n"
        for patch in (
            header + "GIT binary patch\nliteral 1\nAcmZ?\n\n",
            header + "Binary files /dev/null and b/b.bin differ\n",
            modify(new="t\0wo"),
            modify().encode().replace(b"two", b"\xff\xfe"),
            modify(new="\udcff"),
        ):
            with self.subTest(patch=patch):
                self.assertRejected(patch, "binary")

    def test_binary_target(self) -> None:
        for data in (b"one\n\0", b"one\n\xff"):
            (self.root / "a.txt").write_bytes(data)
            self.assertRejected(modify(), "binary")

    def test_malformed(self) -> None:
        for patch in (
            "",
            modify()[:-1],
            modify().replace("+two\n", ""),
            modify().replace("@@ -1 +1 @@", "@@ -1,2 +1 @@"),
            modify().replace("@@ -1 +1 @@", "@@ nonsense @@"),
            rename("a.txt", "a.txt"),
            modify().replace("+1 @@", "+7 @@"),
            modify().replace("-one\n+two\n", " one\n"),
            modify().split("@@")[0],
            "diff --git a/a.txt b/a.txt\n",
            "diff --git a/a.txt b/a.txt\nindex 1111111..2222222 100644\n",
            "diff --git a/n b/n\nnew file mode 100644\nindex 0000000..1234567\n",
        ):
            with self.subTest(patch=patch):
                self.assertRejected(patch, "malformed")

    def test_unsupported(self) -> None:
        for patch in (
            "From: someone\n" + modify(),
            modify() + "-- \n",
            modify().replace("+two\n", "+two\n+extra\n"),
            "diff --cc a.txt\n",
            "diff --git a/a.txt b/c\ncopy from a.txt\ncopy to c\n",
        ):
            with self.subTest(patch=patch):
                self.assertRejected(patch, "unsupported")

    def test_conflicts(self) -> None:
        for patch in (
            modify(old="nope"),
            modify("missing"),
            add("a.txt"),
            add("a.txt/child"),
            "diff --git a/a.txt b/a.txt\ndeleted file mode 100644\n",
            modify().replace("@@ -1 +1 @@", "@@ -2 +2 @@"),
        ):
            with self.subTest(patch=patch):
                self.assertRejected(patch, "conflict")

    def test_limits(self) -> None:
        with mock.patch.object(applier, "MAX_PATCH_BYTES", 10):
            self.assertRejected(modify(), "limit")
        with mock.patch.object(applier, "MAX_FILES", 1):
            self.assertRejected(add("x") + add("y"), "limit")


class TestRollbackAndReport(WorktreeCase):
    def test_failed_write_restores_everything(self) -> None:
        real_replace = os.replace

        def failing(source, target):
            if Path(target).name == "z":
                raise OSError(28, "No space left on device")
            real_replace(source, target)

        with mock.patch.object(applier.os, "replace", failing):
            self.assertRejected(modify() + add("new/f") + add("z"), "io")

    def test_evaluate_and_format(self) -> None:
        applied = evaluate_patch(self.root, modify())
        self.assertEqual(applied["status"], "applied")
        self.assertEqual(format_report(applied), "Graded patch evaluation: applied\n- 'a.txt'\n\nThe Ormas team\n")
        rejected = evaluate_patch(self.root, add("../evil"))
        self.assertEqual((rejected["status"], rejected["code"], rejected["path"]), ("rejected", "path", "../evil"))
        self.assertNotIn(str(self.base), format_report(rejected))
        self.assertTrue(format_report(rejected).endswith("The Ormas team\n"))

    def test_parse_is_deterministic(self) -> None:
        patch = modify() + add("n")
        self.assertEqual(parse_patch(patch), parse_patch(patch.encode()))


if __name__ == "__main__":
    unittest.main()
