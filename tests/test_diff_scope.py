import textwrap
import unittest

from repo_ready.diff_scope import (
    filter_findings_to_paths,
    parse_unified_diff_paths,
)
from repo_ready.models import FAIL, WARN, Finding


def parse(text: str) -> tuple[str, ...]:
    return parse_unified_diff_paths(textwrap.dedent(text).lstrip("\n"))


class TestParseUnifiedDiffPaths(unittest.TestCase):
    def test_empty_and_whitespace_only_diffs(self) -> None:
        self.assertEqual(parse_unified_diff_paths(""), ())
        self.assertEqual(parse_unified_diff_paths("\n\n"), ())

    def test_single_modified_file(self) -> None:
        diff = """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1,2 +1,2 @@
            -old
            +new
        """
        self.assertEqual(parse(diff), ("src/app.py",))

    def test_multiple_files_are_sorted_and_deduplicated(self) -> None:
        diff = """
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -2 +2 @@
            -c
            +d
        """
        self.assertEqual(parse(diff), ("a.py", "z.py"))

    def test_new_file_from_dev_null(self) -> None:
        diff = """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1 @@
            +hello
        """
        self.assertEqual(parse(diff), ("new.py",))

    def test_deleted_file_is_skipped(self) -> None:
        diff = """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -goodbye
        """
        self.assertEqual(parse(diff), ())

    def test_deleted_binary_file_is_skipped(self) -> None:
        diff = """
            diff --git a/image.png b/image.png
            deleted file mode 100644
            index 1111111..0000000
            Binary files a/image.png and /dev/null differ
        """
        self.assertEqual(parse(diff), ())

    def test_pure_rename_uses_destination_only(self) -> None:
        diff = """
            diff --git a/old.py b/pkg/new.py
            similarity index 100%
            rename from old.py
            rename to pkg/new.py
        """
        self.assertEqual(parse(diff), ("pkg/new.py",))

    def test_pure_copy_uses_destination_only(self) -> None:
        diff = """
            diff --git a/source.py b/copy.py
            similarity index 100%
            copy from source.py
            copy to copy.py
        """
        self.assertEqual(parse(diff), ("copy.py",))

    def test_rename_with_edits_uses_plus_header(self) -> None:
        diff = """
            diff --git a/old.py b/new.py
            similarity index 80%
            rename from old.py
            rename to new.py
            --- a/old.py
            +++ b/new.py
            @@ -1,2 +1,2 @@
            -a
            +b
        """
        self.assertEqual(parse(diff), ("new.py",))

    def test_mode_only_change_uses_diff_git_b_path(self) -> None:
        diff = """
            diff --git a/script.sh b/script.sh
            old mode 100644
            new mode 100755
        """
        self.assertEqual(parse(diff), ("script.sh",))

    def test_binary_modification_uses_diff_git_b_path(self) -> None:
        diff = """
            diff --git a/assets/logo.png b/assets/logo.png
            index 1111111..2222222 100644
            Binary files a/assets/logo.png and b/assets/logo.png differ
        """
        self.assertEqual(parse(diff), ("assets/logo.png",))

    def test_quoted_paths_with_spaces(self) -> None:
        diff = """
            diff --git "a/dir/space name.py" "b/dir/space name.py"
            --- "a/dir/space name.py"
            +++ "b/dir/space name.py"
            @@ -1 +1 @@
            -a
            +b
        """
        self.assertEqual(parse(diff), ("dir/space name.py",))

    def test_quoted_paths_with_escaped_quotes_and_backslashes(self) -> None:
        diff = (
            'diff --git "a/say \\"hi\\".py" "b/say \\"hi\\".py"\n'
            '--- "a/say \\"hi\\".py"\n'
            '+++ "b/say \\"hi\\".py"\n'
        )
        self.assertEqual(parse(diff), ('say "hi".py',))

    def test_quoted_paths_with_octal_utf8_bytes(self) -> None:
        diff = (
            'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
            '--- "a/caf\\303\\251.py"\n'
            '+++ "b/caf\\303\\251.py"\n'
        )
        self.assertEqual(parse(diff), ("café.py",))

    def test_quoted_paths_with_escaped_tab(self) -> None:
        diff = (
            'diff --git "a/tab\\tname.py" "b/tab\\tname.py"\n'
            '+++ "b/tab\\tname.py"\n'
        )
        self.assertEqual(parse(diff), ("tab\tname.py",))

    def test_unquoted_paths_with_spaces(self) -> None:
        diff = """
            diff --git a/my file.py b/my file.py
            --- a/my file.py
            +++ b/my file.py
            @@ -1 +1 @@
            -a
            +b
        """
        self.assertEqual(parse(diff), ("my file.py",))

    def test_plain_unified_diff_without_git_header(self) -> None:
        diff = """
            --- a/old.txt
            +++ b/new.txt
            @@ -1 +1 @@
            -a
            +b
        """
        self.assertEqual(parse(diff), ("new.txt",))

    def test_multiple_plain_unified_diffs(self) -> None:
        diff = """
            --- a/b.txt
            +++ b/b.txt
            @@ -1 +1 @@
            -a
            +b
            --- a/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
            -a
            +b
        """
        self.assertEqual(parse(diff), ("a.txt", "b.txt"))

    def test_header_lookalikes_inside_hunks_are_ignored(self) -> None:
        diff = """
            diff --git a/real.py b/real.py
            --- a/real.py
            +++ b/real.py
            @@ -1,2 +1,2 @@
            --- a/evil.py
            +++ b/evil.py
        """
        self.assertEqual(parse(diff), ("real.py",))

    def test_no_newline_markers_are_tolerated(self) -> None:
        diff = """
            diff --git a/f.py b/f.py
            --- a/f.py
            +++ b/f.py
            @@ -1 +1 @@
            -old
            \\ No newline at end of file
            +new
            \\ No newline at end of file
        """
        self.assertEqual(parse(diff), ("f.py",))

    def test_crlf_line_endings(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\r\n"
            "--- a/f.py\r\n"
            "+++ b/f.py\r\n"
            "@@ -1 +1 @@\r\n"
            "-a\r\n"
            "+b\r\n"
        )
        self.assertEqual(parse_unified_diff_paths(diff), ("f.py",))

    def test_paths_are_normalized(self) -> None:
        diff = """
            diff --git a/./pkg//mod.py b/./pkg//mod.py
            --- a/./pkg//mod.py
            +++ b/./pkg//mod.py
        """
        self.assertEqual(parse(diff), ("pkg/mod.py",))

    def test_traversal_paths_are_ignored(self) -> None:
        diff = """
            diff --git a/../../evil.py b/../../evil.py
            --- a/../../evil.py
            +++ b/../../evil.py
        """
        self.assertEqual(parse(diff), ())

    def test_absolute_paths_are_ignored(self) -> None:
        diff = """
            --- /dev/null
            +++ /etc/passwd
        """
        self.assertEqual(parse(diff), ())

    def test_windows_absolute_paths_are_ignored(self) -> None:
        diff = "diff --git a/C:\\repo\\x.py b/C:\\repo\\x.py\n"
        self.assertEqual(parse(diff), ())

    def test_unsafe_plus_path_does_not_fall_back_to_header(self) -> None:
        diff = """
            diff --git a/safe.py b/safe.py
            --- a/safe.py
            +++ b/../safe.py
        """
        self.assertEqual(parse(diff), ())

    def test_dev_null_lookalike_is_a_normal_file(self) -> None:
        diff = """
            diff --git a/dev/null b/dev/null
            --- a/dev/null
            +++ b/dev/null
        """
        self.assertEqual(parse(diff), ("dev/null",))

    def test_result_is_deterministic(self) -> None:
        diff = """
            diff --git a/b.py b/b.py
            --- a/b.py
            +++ b/b.py
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
        """
        first = parse(diff)
        self.assertEqual(first, parse(diff))
        self.assertEqual(first, ("a.py", "b.py"))
        self.assertIsInstance(first, tuple)


class TestFilterFindingsToPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.app = Finding("scan.app", WARN, "app", ("src/app.py:12",))
        self.lib = Finding(
            "scan.lib", WARN, "lib", ("src/lib.py:3", "src/app.py:9")
        )
        self.repo = Finding("config.invalid", FAIL, "repo-level")
        self.other = Finding("lock.missing", WARN, "other", ("package-lock.json",))
        self.findings = (self.app, self.lib, self.repo, self.other)

    def ids(self, findings) -> list[str]:
        return [finding.id for finding in findings]

    def test_keeps_findings_with_matching_path_evidence(self) -> None:
        result = filter_findings_to_paths(self.findings, ("src/app.py",))
        self.assertEqual(self.ids(result), ["config.invalid", "scan.app", "scan.lib"])

    def test_matching_uses_path_part_of_line_evidence(self) -> None:
        finding = Finding("scan.x", WARN, "x", ("pkg/mod.py:42",))
        self.assertEqual(
            filter_findings_to_paths((finding,), ("pkg/mod.py",)), (finding,)
        )

    def test_line_and_column_evidence(self) -> None:
        finding = Finding("scan.x", WARN, "x", ("pkg/mod.py:42:7",))
        self.assertEqual(
            filter_findings_to_paths((finding,), ("pkg/mod.py",)), (finding,)
        )

    def test_any_intersecting_evidence_keeps_whole_finding(self) -> None:
        result = filter_findings_to_paths((self.lib,), ("src/lib.py",))
        self.assertEqual(result, (self.lib,))
        self.assertEqual(result[0].evidence, ("src/app.py:9", "src/lib.py:3"))

    def test_repo_level_findings_are_included_by_default(self) -> None:
        result = filter_findings_to_paths((self.repo,), ("src/app.py",))
        self.assertEqual(result, (self.repo,))

    def test_repo_level_findings_can_be_excluded(self) -> None:
        result = filter_findings_to_paths(
            self.findings, ("src/app.py",), include_repo_level=False
        )
        self.assertEqual(self.ids(result), ["scan.app", "scan.lib"])

    def test_empty_changed_paths_keep_only_repo_level_findings(self) -> None:
        self.assertEqual(filter_findings_to_paths(self.findings, ()), (self.repo,))
        self.assertEqual(
            filter_findings_to_paths(self.findings, (), include_repo_level=False), ()
        )

    def test_prefix_lookalikes_do_not_match(self) -> None:
        finding = Finding("scan.x", WARN, "x", ("src/app.pyc:1",))
        self.assertEqual(filter_findings_to_paths((finding,), ("src/app.py",)), ())

    def test_changed_paths_are_normalized(self) -> None:
        result = filter_findings_to_paths(
            (self.app,), ("./src/app.py", "src\\lib.py", "../escape")
        )
        self.assertEqual(result, (self.app,))

    def test_unsafe_changed_paths_are_ignored(self) -> None:
        result = filter_findings_to_paths(
            (self.app, self.repo), ("../secret", "/etc/passwd")
        )
        self.assertEqual(result, (self.repo,))

    def test_accepts_iterables_and_does_not_mutate_input(self) -> None:
        findings = [self.other, self.app, self.repo]
        snapshot = list(findings)
        result = filter_findings_to_paths(
            (finding for finding in findings), (path for path in ("src/app.py",))
        )
        self.assertEqual(findings, snapshot)
        self.assertEqual(self.ids(result), ["config.invalid", "scan.app"])
        self.assertIsInstance(result, tuple)

    def test_output_is_sorted_and_deterministic(self) -> None:
        forward = filter_findings_to_paths(self.findings, ("src/app.py",))
        backward = filter_findings_to_paths(
            tuple(reversed(self.findings)), ("src/app.py",)
        )
        self.assertEqual(forward, backward)
        self.assertEqual(
            self.ids(forward), ["config.invalid", "scan.app", "scan.lib"]
        )

    def test_parse_then_filter_integration(self) -> None:
        diff = """
            diff --git a/src/app.py b/src/app.py
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1 +1 @@
            -a
            +b
        """
        changed = parse(diff)
        self.assertEqual(changed, ("src/app.py",))
        self.assertEqual(
            self.ids(filter_findings_to_paths(self.findings, changed)),
            ["config.invalid", "scan.app", "scan.lib"],
        )


if __name__ == "__main__":
    unittest.main()