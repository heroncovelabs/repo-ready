import unittest

from repo_ready.diff_binary_and_bom_guard import (
    BINARY,
    BOM,
    CONFLICT_MARKER,
    CRLF,
    DiffGuardError,
    Finding,
    PatchCleanlinessError,
    assert_clean,
    format_report,
    scan_diff,
)

BOM_CHAR = chr(0xFEFF)


def _diff(path: str, hunk: str, body: list[str]) -> str:
    header = [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}", hunk]
    return "\n".join([*header, *body]) + "\n"


CLEAN_DIFF = _diff(
    "src/app.py",
    "@@ -1,3 +1,3 @@",
    [" import os", "-print('old')", "+print('new')", " os.getcwd()"],
)


class TestCleanDiffs(unittest.TestCase):
    def test_clean_diff_has_no_findings(self) -> None:
        self.assertEqual(scan_diff(CLEAN_DIFF), ())
        assert_clean(CLEAN_DIFF)

    def test_empty_diff_is_clean(self) -> None:
        self.assertEqual(scan_diff(""), ())
        self.assertEqual(scan_diff(b""), ())

    def test_removed_artifacts_are_not_reported(self) -> None:
        diff = _diff(
            "README.md",
            "@@ -1,3 +1,3 @@",
            [f"-{BOM_CHAR}# Title\r", "-<<<<<<< HEAD", "-=======", "+# Title", "+x", "+y"],
        )
        self.assertEqual(scan_diff(diff), ())

    def test_added_line_starting_with_plus_plus_is_body_not_header(self) -> None:
        diff = _diff("a.txt", "@@ -0,0 +1,2 @@", ["+++ counter", "+--- rule"])
        self.assertEqual(scan_diff(diff), ())

    def test_no_newline_marker_and_stripped_context_lines(self) -> None:
        diff = _diff(
            "a.txt",
            "@@ -1,3 +1,3 @@",
            ["", "-old", "\\ No newline at end of file", "+new", " tail"],
        )
        self.assertEqual(scan_diff(diff), ())

    def test_header_crlf_does_not_count_as_finding(self) -> None:
        diff = "diff --git a/a.txt b/a.txt\r\n--- a/a.txt\r\n+++ b/a.txt\r\n"
        self.assertEqual(scan_diff(diff), ())


class TestBom(unittest.TestCase):
    def test_bom_at_start_of_new_file(self) -> None:
        diff = _diff("src/mod.py", "@@ -0,0 +1,2 @@", [f"+{BOM_CHAR}import os", "+x = 1"])
        self.assertEqual(
            scan_diff(diff),
            (Finding("src/mod.py", 1, BOM, "UTF-8 byte order mark at start of file"),),
        )

    def test_bom_inside_later_line(self) -> None:
        diff = _diff("a.txt", "@@ -4,1 +4,2 @@", [" keep", f"+{BOM_CHAR}pasted"])
        self.assertEqual(
            scan_diff(diff),
            (Finding("a.txt", 5, BOM, "UTF-8 byte order mark inside line"),),
        )

    def test_bom_from_bytes_input(self) -> None:
        diff = _diff("a.txt", "@@ -0,0 +1 @@", [f"+{BOM_CHAR}text"])
        findings = scan_diff(diff.encode("utf-8"))
        self.assertEqual([f.kind for f in findings], [BOM])


class TestCrlf(unittest.TestCase):
    def test_each_crlf_line_is_reported_with_new_line_number(self) -> None:
        diff = _diff(
            "docs/guide.md",
            "@@ -10,2 +10,4 @@",
            [" intro", "+first\r", "+second", "+third\r", "-gone"],
        )
        self.assertEqual(
            scan_diff(diff),
            (
                Finding("docs/guide.md", 11, CRLF, "CRLF line ending"),
                Finding("docs/guide.md", 13, CRLF, "CRLF line ending"),
            ),
        )

    def test_crlf_in_context_line_is_ignored(self) -> None:
        diff = _diff("a.txt", "@@ -1,2 +1,2 @@", [" legacy\r", "-a", "+b"])
        self.assertEqual(scan_diff(diff), ())


class TestConflictMarkers(unittest.TestCase):
    def test_all_marker_kinds_are_reported(self) -> None:
        body = ["+<<<<<<< HEAD", "+ours", "+||||||| base", "+=======", "+theirs", "+>>>>>>> topic"]
        diff = _diff("src/app.py", "@@ -0,0 +1,6 @@", body)
        lines = [f.line for f in scan_diff(diff) if f.kind == CONFLICT_MARKER]
        self.assertEqual(lines, [1, 3, 4, 6])

    def test_marker_with_crlf_reports_both(self) -> None:
        diff = _diff("a.txt", "@@ -0,0 +1 @@", ["+=======\r"])
        self.assertEqual([f.kind for f in scan_diff(diff)], [CONFLICT_MARKER, CRLF])

    def test_lookalikes_are_not_markers(self) -> None:
        body = ["+========", "+<<<<<<", "+ >>>>>>> indented", "+a <<<<<<< b", "+>>>>>>>>x"]
        diff = _diff("a.rst", "@@ -0,0 +1,5 @@", body)
        self.assertEqual(scan_diff(diff), ())


class TestBinary(unittest.TestCase):
    def test_binary_files_differ_line(self) -> None:
        diff = (
            "diff --git a/img/logo.png b/img/logo.png\n"
            "Binary files a/img/logo.png and b/img/logo.png differ\n"
        )
        self.assertEqual(
            scan_diff(diff),
            (Finding("img/logo.png", 0, BINARY, "binary file in text diff"),),
        )

    def test_deleted_binary_uses_old_path(self) -> None:
        diff = "Binary files a/old.bin and /dev/null differ\n"
        self.assertEqual([f.path for f in scan_diff(diff)], ["old.bin"])

    def test_git_binary_patch(self) -> None:
        diff = (
            "diff --git a/data.bin b/data.bin\n"
            "new file mode 100644\n"
            "GIT binary patch\n"
            "literal 4\n"
            "LcmZQzWMT#Y01f~L\n"
            "\n"
        )
        self.assertEqual(
            scan_diff(diff),
            (Finding("data.bin", 0, BINARY, "binary file in text diff"),),
        )

    def test_nul_byte_in_added_line(self) -> None:
        diff = _diff("a.txt", "@@ -0,0 +1 @@", ["+ab\x00cd"])
        self.assertEqual(
            scan_diff(diff),
            (Finding("a.txt", 1, BINARY, "NUL byte in added text line"),),
        )


class TestPaths(unittest.TestCase):
    def test_new_file_and_deleted_file_paths(self) -> None:
        new_file = (
            "diff --git a/new.txt b/new.txt\n--- /dev/null\n+++ b/new.txt\n"
            "@@ -0,0 +1 @@\n+x\r\n"
        )
        self.assertEqual([f.path for f in scan_diff(new_file)], ["new.txt"])
        deleted = "--- a/gone.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\r\n"
        self.assertEqual(scan_diff(deleted), ())

    def test_timestamps_after_tab_are_ignored(self) -> None:
        diff = "--- a.txt\t2026-01-01\n+++ b.txt\t2026-01-02\n@@ -0,0 +1 @@\n+x\r\n"
        self.assertEqual([f.path for f in scan_diff(diff)], ["b.txt"])

    def test_hunk_without_headers_uses_placeholder_path(self) -> None:
        self.assertEqual([f.path for f in scan_diff("@@ -0,0 +1 @@\n+x\r\n")], ["<unknown>"])


class TestMultiFileAndDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.diff = (
            _diff("z.txt", "@@ -0,0 +1 @@", ["+z\r"])
            + "Binary files a/m.png and b/m.png differ\n"
            + _diff("a.txt", "@@ -0,0 +1,2 @@", [f"+{BOM_CHAR}a", "+>>>>>>> x"])
        )

    def test_findings_are_sorted_by_path_then_line(self) -> None:
        self.assertEqual(
            [(f.path, f.line, f.kind) for f in scan_diff(self.diff)],
            [("a.txt", 1, BOM), ("a.txt", 2, CONFLICT_MARKER), ("m.png", 0, BINARY), ("z.txt", 1, CRLF)],
        )

    def test_repeated_scans_are_identical(self) -> None:
        self.assertEqual(scan_diff(self.diff), scan_diff(self.diff.encode("utf-8")))

    def test_assert_clean_raises_with_findings(self) -> None:
        with self.assertRaises(PatchCleanlinessError) as ctx:
            assert_clean(self.diff)
        self.assertEqual(ctx.exception.findings, scan_diff(self.diff))
        self.assertIn("4 patch cleanliness finding(s)", str(ctx.exception))
        self.assertIn("z.txt:1: crlf: CRLF line ending", str(ctx.exception))


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_text_types(self) -> None:
        for bad in (None, 42, ["+x"], bytearray(b"x")):
            with self.subTest(bad=bad), self.assertRaises(DiffGuardError):
                scan_diff(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_utf8_bytes(self) -> None:
        with self.assertRaises(DiffGuardError):
            scan_diff(b"@@ -0,0 +1 @@\n+\xff\xfe\n")

    def test_rejects_malformed_hunk_headers(self) -> None:
        for header in ("@@ broken @@", "@@ -a,1 +1,1 @@", "@@ -0,0 +0,0 @@"):
            with self.subTest(header=header), self.assertRaises(DiffGuardError):
                scan_diff(f"{header}\n")

    def test_rejects_truncated_hunk(self) -> None:
        with self.assertRaises(DiffGuardError) as ctx:
            scan_diff("--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n a\n")
        self.assertIn("'a.txt'", str(ctx.exception))

    def test_rejects_unexpected_line_inside_hunk(self) -> None:
        for body in ("+a\n+b\n", "-a\n-b\n", "?a\n"):
            with self.subTest(body=body), self.assertRaises(DiffGuardError):
                scan_diff("@@ -1 +1 @@\n" + body)

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(DiffGuardError, ValueError))
        self.assertTrue(issubclass(PatchCleanlinessError, DiffGuardError))


class TestReport(unittest.TestCase):
    def test_clean_report_is_signed(self) -> None:
        self.assertEqual(
            format_report(()),
            "Patch is clean: no BOM, CRLF, conflict marker or binary findings.\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_report_lists_findings_in_order(self) -> None:
        findings = (
            Finding("b.txt", 2, CRLF, "CRLF line ending"),
            Finding("a.txt", 1, BOM, "UTF-8 byte order mark at start of file"),
        )
        self.assertEqual(
            format_report(findings),
            "2 patch cleanliness finding(s):\n"
            "- a.txt:1: bom: UTF-8 byte order mark at start of file\n"
            "- b.txt:2: crlf: CRLF line ending\n"
            "\n"
            "-- The Ormas team\n",
        )


if __name__ == "__main__":
    unittest.main()
