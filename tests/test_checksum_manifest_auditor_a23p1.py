import dataclasses
import unittest

from repo_ready.checksum_manifest_auditor_a23p1 import (
    CSUM001,
    CSUM002,
    CSUM003,
    CSUM004,
    CSUM005,
    CSUM006,
    CSUM007,
    ERROR,
    WARN,
    ChecksumAudit,
    ChecksumEntry,
    ChecksumFinding,
    audit_checksum_manifest,
)

A = "a" * 64
B = "b" * 64


def rules(audit: ChecksumAudit) -> list[tuple[int, str]]:
    return [(f.line, f.rule_id) for f in audit.findings]


class TestParsing(unittest.TestCase):
    def test_text_and_binary_modes(self) -> None:
        audit = audit_checksum_manifest(f"{A}  dist/a.tar.gz\n{B} *dist/b.whl\n")
        self.assertEqual(
            audit.entries,
            (
                ChecksumEntry(1, A, "dist/a.tar.gz", False),
                ChecksumEntry(2, B, "dist/b.whl", True),
            ),
        )
        self.assertEqual(audit.findings, ())
        self.assertTrue(audit.ok)

    def test_comments_blank_lines_crlf_and_missing_final_newline(self) -> None:
        audit = audit_checksum_manifest(f"# release\r\n\r\n{A}  one\r\n{B}  two")
        self.assertEqual([(e.line, e.path) for e in audit.entries], [(3, "one"), (4, "two")])
        self.assertEqual(audit.findings, ())

    def test_spaces_and_unicode_separators_stay_in_the_path(self) -> None:
        audit = audit_checksum_manifest(f"{A}   lead and trail \n{B}  x\u2028y\n")
        self.assertEqual([e.path for e in audit.entries], [" lead and trail ", "x\u2028y"])
        self.assertEqual(audit.findings, ())

    def test_escaped_backslash_is_decoded(self) -> None:
        audit = audit_checksum_manifest(f"\\{A}  a\\\\nb\n")
        self.assertEqual(audit.entries[0].path, "a\\nb")
        self.assertEqual(rules(audit), [(1, CSUM006)])

    def test_escaped_newline_is_decoded_and_reported(self) -> None:
        audit = audit_checksum_manifest(f"\\{A} *a\\nb\\r\n")
        self.assertEqual(audit.entries, (ChecksumEntry(1, A, "a\nb\r", True),))
        self.assertEqual(rules(audit), [(1, CSUM006)])
        self.assertNotIn("\n", audit.findings[0].message)

    def test_malformed_lines(self) -> None:
        for line in (
            A,
            f"{A} one-space",
            f"{A}  ",
            f"{A}\tpath",
            f"  {A}  path",
            f"SHA256 (path) = {A}",
            f"\\{A}  bad\\tescape",
            f"\\{A}  trailing\\",
            "   ",
        ):
            with self.subTest(line=line):
                audit = audit_checksum_manifest(line)
                self.assertEqual(rules(audit), [(1, CSUM001)])
                self.assertEqual(audit.entries, ())
                self.assertFalse(audit.ok)

    def test_manifest_without_checksum_lines(self) -> None:
        for text in ("", "\n\n", "# only a comment\n"):
            with self.subTest(text=text):
                audit = audit_checksum_manifest(text)
                self.assertEqual(rules(audit), [(0, CSUM007)])
                self.assertFalse(audit.ok)


class TestDigests(unittest.TestCase):
    def test_invalid_digests(self) -> None:
        for digest in ("a" * 63, "a" * 65, "g" * 64, "d41d8cd98f00b204e9800998ecf8427e"):
            with self.subTest(digest=digest):
                audit = audit_checksum_manifest(f"{digest}  file")
                self.assertEqual(rules(audit), [(1, CSUM002)])
                self.assertEqual(audit.entries, ())
                self.assertNotIn(digest, audit.findings[0].message)

    def test_uppercase_digest_warns_and_is_normalised(self) -> None:
        audit = audit_checksum_manifest(f"{A.upper()}  file")
        self.assertEqual(audit.findings, (ChecksumFinding(CSUM003, WARN, 1, "digest is not lowercase"),))
        self.assertEqual(audit.entries[0].digest, A)
        self.assertTrue(audit.ok)


class TestDuplicates(unittest.TestCase):
    def test_same_digest_is_a_warning(self) -> None:
        audit = audit_checksum_manifest(f"{A}  file\n{A.upper()} *file\n")
        self.assertEqual(rules(audit), [(2, CSUM003), (2, CSUM004)])
        self.assertTrue(audit.ok)

    def test_different_digest_is_an_error_across_spellings(self) -> None:
        audit = audit_checksum_manifest(f"{A}  d/f\n{B}  ./d//f\n{B}  d/./f\n")
        self.assertEqual(rules(audit), [(2, CSUM005), (3, CSUM005)])
        self.assertEqual(audit.findings[1].severity, ERROR)
        self.assertIn("from line 1", audit.findings[1].message)
        self.assertFalse(audit.ok)

    def test_invalid_first_digest_does_not_hide_a_later_conflict(self) -> None:
        audit = audit_checksum_manifest(f"bad  f\n{A}  f\n{B}  f\n")
        self.assertEqual(rules(audit), [(1, CSUM002), (2, CSUM004), (3, CSUM005)])

    def test_case_and_relative_prefix_are_distinct(self) -> None:
        audit = audit_checksum_manifest(f"{A}  f\n{B}  F\n{B}  d/f\n")
        self.assertEqual(audit.findings, ())


class TestPathSafety(unittest.TestCase):
    def test_unsafe_paths(self) -> None:
        cases = {
            "/etc/passwd": "is absolute",
            "//server/share": "is absolute",
            "..": "'..'",
            "../up": "'..'",
            "a/../../b": "'..'",
            "a/..": "'..'",
            "./../b": "'..'",
            "..\\up": "backslash",
            "C:/Windows/x": "drive-qualified",
            "./c:x": "drive-qualified",
            "-": "standard input",
            ".": "does not name a file",
            "dir/": "does not name a file",
            "dir/.": "does not name a file",
            "a\x00b": "control character",
            "a\x1b[31m": "control character",
        }
        for path, reason in cases.items():
            with self.subTest(path=path):
                audit = audit_checksum_manifest(f"{A}  {path}")
                self.assertEqual(rules(audit), [(1, CSUM006)])
                self.assertIn(reason, audit.findings[0].message)
                self.assertNotIn("\x1b", audit.findings[0].message)
                self.assertFalse(audit.ok)

    def test_safe_lookalikes(self) -> None:
        for path in ("..a", "a..", "...", "a/..b/c", ".hidden", "./file", "-x", "~/x", "d/a:b"):
            with self.subTest(path=path):
                self.assertEqual(audit_checksum_manifest(f"{A}  {path}").findings, ())

    def test_path_is_checked_even_with_an_invalid_digest(self) -> None:
        audit = audit_checksum_manifest("nothex  ../x")
        self.assertEqual(rules(audit), [(1, CSUM002), (1, CSUM006)])


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_are_equal_and_sorted(self) -> None:
        text = f"{B}  /z\njunk\n{A}  /z\n"
        first = audit_checksum_manifest(text)
        self.assertEqual(first, audit_checksum_manifest(text))
        self.assertEqual(rules(first), [(1, CSUM006), (2, CSUM001), (3, CSUM005), (3, CSUM006)])

    def test_results_are_frozen(self) -> None:
        audit = audit_checksum_manifest(f"{A}  f")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            audit.entries[0].path = "g"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
