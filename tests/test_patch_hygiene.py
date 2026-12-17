import dataclasses
import textwrap
import unittest

from repo_ready.patch_hygiene import (
    BINARY,
    DISALLOWED_PATH,
    IMMUTABLE_PATH,
    MALFORMED,
    PATH_TRAVERSAL,
    TOO_LARGE,
    TOO_MANY_FILES,
    PatchAudit,
    PatchViolation,
    audit_unified_diff,
)


def diff(text: str) -> str:
    return textwrap.dedent(text)


def edit(path: str, old: str = "a", new: str = "b") -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1 +1 @@\n"
        f"-{old}\n"
        f"+{new}\n"
    )


def codes(audit: PatchAudit) -> list[tuple[str, str]]:
    return [(v.code, v.path) for v in audit.violations]


class TestCleanPatches(unittest.TestCase):
    def test_simple_edit_is_ok(self) -> None:
        text = edit("src/app.py")
        audit = audit_unified_diff(text)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.paths, ("src/app.py",))
        self.assertEqual(audit.file_count, 1)
        self.assertEqual(audit.byte_count, len(text.encode("utf-8")))
        self.assertEqual(audit.violations, ())

    def test_empty_and_blank_diffs_are_ok(self) -> None:
        for text in ("", "\n\n", "   "):
            with self.subTest(text=text):
                audit = audit_unified_diff(text)
                self.assertTrue(audit.ok)
                self.assertEqual((audit.paths, audit.file_count), ((), 0))

    def test_new_and_deleted_files_report_real_side(self) -> None:
        text = diff(
            """\
            diff --git a/new.txt b/new.txt
            new file mode 100644
            --- /dev/null
            +++ b/new.txt
            @@ -0,0 +1 @@
            +hello
            diff --git a/old.txt b/old.txt
            deleted file mode 100644
            --- a/old.txt
            +++ /dev/null
            @@ -1 +0,0 @@
            -bye
            """
        )
        audit = audit_unified_diff(text)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.paths, ("new.txt", "old.txt"))

    def test_rename_reports_both_sides(self) -> None:
        text = diff(
            """\
            diff --git a/src/old.py b/src/new.py
            similarity index 100%
            rename from src/old.py
            rename to src/new.py
            """
        )
        audit = audit_unified_diff(text)
        self.assertEqual(audit.paths, ("src/new.py", "src/old.py"))
        self.assertEqual(audit.file_count, 2)

    def test_hunk_content_is_not_parsed_as_headers(self) -> None:
        text = edit("a.txt", old="-- ../../etc/passwd", new="++ /etc/shadow")
        audit = audit_unified_diff(text)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.paths, ("a.txt",))

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = diff(
            """\
            --- a/README.md\t2024-01-01 00:00:00
            +++ b/README.md\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -x
            +y
            """
        )
        audit = audit_unified_diff(text)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.paths, ("README.md",))

    def test_quoted_paths_are_decoded(self) -> None:
        text = diff(
            """\
            diff --git "a/dir/sp ace.txt" "b/dir/sp ace.txt"
            --- "a/dir/sp ace.txt"
            +++ "b/dir/sp ace.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(audit_unified_diff(text).paths, ("dir/sp ace.txt",))


class TestBinary(unittest.TestCase):
    def test_git_binary_patch(self) -> None:
        text = diff(
            """\
            diff --git a/img.png b/img.png
            new file mode 100644
            index 0000000..1111111
            GIT binary patch
            literal 4
            LcmZQzWMT#Y01f~L

            literal 0
            HcmV?d00001

            """
        )
        audit = audit_unified_diff(text)
        self.assertFalse(audit.ok)
        self.assertEqual(codes(audit), [(BINARY, "img.png")])

    def test_binary_files_differ(self) -> None:
        text = "diff --git a/x.bin b/x.bin\nBinary files a/x.bin and b/x.bin differ\n"
        self.assertEqual(codes(audit_unified_diff(text)), [(BINARY, "x.bin")])

    def test_binary_marker_without_header(self) -> None:
        text = "Binary files a/x.bin and b/x.bin differ\n"
        self.assertEqual(
            codes(audit_unified_diff(text)), [(BINARY, ""), (MALFORMED, "")]
        )


class TestPathTraversal(unittest.TestCase):
    def test_dotdot_and_absolute_paths(self) -> None:
        text = diff(
            """\
            --- a/../outside.txt
            +++ b/../outside.txt
            @@ -1 +1 @@
            -a
            +b
            --- /etc/passwd
            +++ /etc/passwd
            @@ -1 +1 @@
            -a
            +b
            """
        )
        audit = audit_unified_diff(text)
        self.assertEqual(
            codes(audit),
            [(PATH_TRAVERSAL, "../outside.txt"), (PATH_TRAVERSAL, "/etc/passwd")],
        )
        self.assertEqual(audit.paths, ())
        self.assertEqual(audit.file_count, 2)

    def test_rename_escaping_repository(self) -> None:
        text = diff(
            """\
            diff --git a/ok.txt b/ok.txt
            rename from ok.txt
            rename to ../../escape.txt
            """
        )
        audit = audit_unified_diff(text)
        self.assertEqual(codes(audit), [(PATH_TRAVERSAL, "../../escape.txt")])
        self.assertEqual(audit.paths, ("ok.txt",))

    def test_backslash_and_windows_paths(self) -> None:
        text = (
            "--- a/src\\..\\..\\x\n+++ b/src\\..\\..\\x\n"
            "--- C:\\Windows\\x\n+++ C:\\Windows\\x\n"
        )
        audit = audit_unified_diff(text)
        self.assertEqual({v.code for v in audit.violations}, {PATH_TRAVERSAL})
        self.assertEqual(audit.paths, ())

    def test_nul_byte_and_empty_path(self) -> None:
        text = '--- a/x\x00y\n+++ b/x\x00y\n--- ""\n+++ ""\n'
        audit = audit_unified_diff(text)
        self.assertEqual({v.code for v in audit.violations}, {PATH_TRAVERSAL})
        self.assertEqual(audit.paths, ())


class TestAllowedAndImmutable(unittest.TestCase):
    def test_allowed_files_and_directories(self) -> None:
        text = edit("src/pkg/mod.py") + edit("docs/readme.md") + edit("setup.py")
        audit = audit_unified_diff(text, allowed_paths=["src/", "setup.py"])
        self.assertEqual(codes(audit), [(DISALLOWED_PATH, "docs/readme.md")])

    def test_directory_entry_does_not_match_sibling_prefix(self) -> None:
        audit = audit_unified_diff(edit("srcx/a.py"), allowed_paths=["src"])
        self.assertEqual(codes(audit), [(DISALLOWED_PATH, "srcx/a.py")])

    def test_empty_allowed_list_rejects_everything(self) -> None:
        audit = audit_unified_diff(edit("a.py"), allowed_paths=[])
        self.assertEqual(codes(audit), [(DISALLOWED_PATH, "a.py")])

    def test_dot_allows_whole_repository(self) -> None:
        self.assertTrue(audit_unified_diff(edit("deep/a.py"), allowed_paths=["."]).ok)

    def test_immutable_edit_delete_and_rename(self) -> None:
        text = edit("tests/test_smoke.py") + diff(
            """\
            diff --git a/pyproject.toml b/pyproject.toml
            deleted file mode 100644
            --- a/pyproject.toml
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            diff --git a/locks/req.lock b/moved.lock
            rename from locks/req.lock
            rename to moved.lock
            """
        )
        audit = audit_unified_diff(
            text, immutable_paths=("pyproject.toml", "tests/test_smoke.py", "locks")
        )
        self.assertEqual(
            codes(audit),
            [
                (IMMUTABLE_PATH, "locks/req.lock"),
                (IMMUTABLE_PATH, "pyproject.toml"),
                (IMMUTABLE_PATH, "tests/test_smoke.py"),
            ],
        )

    def test_path_can_be_both_disallowed_and_immutable(self) -> None:
        audit = audit_unified_diff(
            edit("./a/b.py"), allowed_paths=["src"], immutable_paths=["a/b.py"]
        )
        self.assertEqual(
            codes(audit), [(DISALLOWED_PATH, "a/b.py"), (IMMUTABLE_PATH, "a/b.py")]
        )


class TestLimits(unittest.TestCase):
    def test_file_limit_boundary(self) -> None:
        text = "".join(edit(f"f{i}.txt") for i in range(3))
        self.assertTrue(audit_unified_diff(text, max_files=3).ok)
        audit = audit_unified_diff(text, max_files=2)
        self.assertEqual(codes(audit), [(TOO_MANY_FILES, "")])
        self.assertIn("3 files (max 2)", audit.violations[0].message)

    def test_byte_limit_boundary_counts_utf8(self) -> None:
        text = edit("a.txt", new="é")
        size = len(text.encode("utf-8"))
        self.assertGreater(size, len(text))
        self.assertTrue(audit_unified_diff(text, max_bytes=size).ok)
        self.assertEqual(
            codes(audit_unified_diff(text, max_bytes=size - 1)), [(TOO_LARGE, "")]
        )

    def test_zero_limits(self) -> None:
        self.assertTrue(audit_unified_diff("", max_files=0, max_bytes=0).ok)

    def test_lone_surrogate_does_not_crash(self) -> None:
        audit = audit_unified_diff(edit("a.txt", new="\ud800"))
        self.assertTrue(audit.ok)
        self.assertGreater(audit.byte_count, 0)


class TestMalformed(unittest.TestCase):
    def test_text_without_file_entries(self) -> None:
        audit = audit_unified_diff("this is not a patch\n")
        self.assertEqual(codes(audit), [(MALFORMED, "")])

    def test_diff_git_header_without_paths(self) -> None:
        audit = audit_unified_diff("diff --git \n")
        self.assertEqual(codes(audit), [(MALFORMED, "")])

    def test_truncated_and_garbled_input_does_not_raise(self) -> None:
        samples = [
            "diff --git a/x b/x\n@@ -1,5 +1,5 @@\n-a\n",
            "@@ -1 +1 @@\n",
            "@@@ -1 -1 +1 @@@\n--- a/x\n",
            '--- "a/unterminated\n+++ b/x\n',
            "\r\n\r\n--- a/x\r\n+++ b/x\r\n",
            "\x00\x01\x02",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertIsInstance(audit_unified_diff(text), PatchAudit)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            audit_unified_diff(b"diff")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_unified_diff("", allowed_paths="src")
        with self.assertRaises(TypeError):
            audit_unified_diff("", immutable_paths=[1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            audit_unified_diff("", immutable_paths=["../x"])
        with self.assertRaises(ValueError):
            audit_unified_diff("", max_files=-1)
        with self.assertRaises(ValueError):
            audit_unified_diff("", max_bytes=-1)
        with self.assertRaises(TypeError):
            audit_unified_diff("", max_files=True)


class TestDeterminismAndSecrets(unittest.TestCase):
    def test_results_are_sorted_deduplicated_and_repeatable(self) -> None:
        text = edit("z.py") + edit("a.py") + edit("z.py")
        first = audit_unified_diff(text, allowed_paths=["src"])
        self.assertEqual(first, audit_unified_diff(text, allowed_paths=["src"]))
        self.assertEqual(first.paths, ("a.py", "z.py"))
        self.assertEqual(
            codes(first), [(DISALLOWED_PATH, "a.py"), (DISALLOWED_PATH, "z.py")]
        )
        self.assertEqual(list(first.violations), sorted(first.violations))

    def test_order_of_entries_does_not_matter(self) -> None:
        one = audit_unified_diff(edit("a.py") + edit("b.py"), allowed_paths=[])
        two = audit_unified_diff(edit("b.py") + edit("a.py"), allowed_paths=[])
        self.assertEqual(one.violations, two.violations)
        self.assertEqual(one.paths, two.paths)

    def test_messages_do_not_echo_hunk_content(self) -> None:
        secret = "AKIA_SUPER_SECRET_TOKEN"
        text = edit("../leak.env", new=f"KEY={secret}") + "Binary files a and b differ\n"
        audit = audit_unified_diff(text, max_files=0, max_bytes=1, allowed_paths=[])
        self.assertFalse(audit.ok)
        self.assertNotIn(secret, repr(audit))

    def test_results_are_frozen(self) -> None:
        audit = audit_unified_diff(edit("a.py"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            audit.paths = ()  # type: ignore[misc]
        violation = PatchViolation(BINARY, "a", "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            violation.code = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
