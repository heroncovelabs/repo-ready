import unittest

from repo_ready.checksum_manifest_auditor import (
    RULES,
    ChecksumManifestReport,
    ManifestEntry,
    ManifestFinding,
    auditChecksumManifest,
)

DIGEST = "ab" * 32
OTHER = "cd" * 32


def rules(text: str) -> list[tuple[int, str, str]]:
    return [(f.line, f.path, f.rule) for f in auditChecksumManifest(text).findings]


class TestParsing(unittest.TestCase):
    def test_clean_manifest_parses_text_and_binary_entries(self) -> None:
        report = auditChecksumManifest(f"{DIGEST}  dist/app.tar.gz\n{OTHER} *dist/app.whl\n")
        self.assertEqual(
            report.entries,
            (
                ManifestEntry(1, DIGEST, "dist/app.tar.gz", False),
                ManifestEntry(2, OTHER, "dist/app.whl", True),
            ),
        )
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)

    def test_empty_and_blank_text_has_no_entries(self) -> None:
        for text in ("", "\n", "   \n\t\n"):
            with self.subTest(text=text):
                self.assertEqual(auditChecksumManifest(text), ChecksumManifestReport((), ()))

    def test_blank_lines_keep_line_numbers_and_crlf_is_accepted(self) -> None:
        report = auditChecksumManifest(f"\r\n{DIGEST}  a.txt\r\n\n{OTHER}  b.txt")
        self.assertEqual([(e.line, e.path) for e in report.entries], [(2, "a.txt"), (4, "b.txt")])
        self.assertTrue(report.ok)

    def test_paths_with_spaces_are_kept_verbatim(self) -> None:
        [entry] = auditChecksumManifest(f"{DIGEST}  my file .txt\n").entries
        self.assertEqual(entry.path, "my file .txt")

    def test_escaped_paths_are_unescaped(self) -> None:
        [entry] = auditChecksumManifest(f"\\{DIGEST}  dir\\\\name\\nline\\r.txt\n").entries
        self.assertEqual(entry.path, "dir\\name\nline\r.txt")
        self.assertEqual(entry.digest, DIGEST)

    def test_invalid_input_type_raises(self) -> None:
        for value in (None, b"bytes", 42, ["line"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    auditChecksumManifest(value)  # type: ignore[arg-type]


class TestMalformedLines(unittest.TestCase):
    def test_lines_without_the_expected_shape_are_malformed(self) -> None:
        for line in ("just-one-token", f"{DIGEST} file.txt", f"  {DIGEST}", f"{DIGEST}\tfile.txt"):
            with self.subTest(line=line):
                report = auditChecksumManifest(line)
                self.assertEqual(rules(line), [(1, line, "malformed_line")])
                self.assertEqual(report.entries, ())
                self.assertFalse(report.ok)

    def test_invalid_escape_is_malformed(self) -> None:
        for line in (f"\\{DIGEST}  bad\\tescape", f"\\{DIGEST}  trailing\\"):
            with self.subTest(line=line):
                self.assertEqual(rules(line), [(1, line, "malformed_line")])

    def test_malformed_line_does_not_stop_parsing(self) -> None:
        report = auditChecksumManifest(f"garbage\n{DIGEST}  ok.txt\n")
        self.assertEqual([e.path for e in report.entries], ["ok.txt"])
        self.assertEqual(rules(f"garbage\n{DIGEST}  ok.txt\n"), [(1, "garbage", "malformed_line")])


class TestDigests(unittest.TestCase):
    def test_invalid_digests_are_errors(self) -> None:
        for digest in ("abc", "g" * 64, DIGEST + "a", DIGEST[:-1], "sha256:" + DIGEST):
            with self.subTest(digest=digest):
                report = auditChecksumManifest(f"{digest}  file.txt")
                [finding] = report.findings
                self.assertEqual((finding.rule, finding.severity), ("invalid_digest", "error"))
                self.assertIn(repr(digest), finding.message)
                self.assertEqual(len(report.entries), 1)

    def test_uppercase_digest_is_a_warning(self) -> None:
        report = auditChecksumManifest(f"{DIGEST.upper()}  file.txt")
        self.assertEqual(
            report.findings,
            (ManifestFinding(1, "file.txt", "uppercase_digest", "warning", "digest is not lowercase hexadecimal"),),
        )
        self.assertTrue(report.ok)


class TestPaths(unittest.TestCase):
    def test_empty_path_is_an_error(self) -> None:
        self.assertEqual(rules(f"{DIGEST}  "), [(1, "", "empty_path")])
        self.assertEqual(rules(f"{DIGEST} *"), [(1, "", "empty_path")])

    def test_absolute_paths_are_errors(self) -> None:
        for path in ("/etc/passwd", "\\\\server\\share", "C:\\Windows\\x.dll", "c:/x.dll"):
            with self.subTest(path=path):
                self.assertEqual(rules(f"{DIGEST}  {path}"), [(1, path, "absolute_path")])

    def test_traversal_components_are_errors(self) -> None:
        for path in ("..", "../secret", "a/../../b", "a\\..\\b", "dir/.."):
            with self.subTest(path=path):
                self.assertEqual(rules(f"{DIGEST}  {path}"), [(1, path, "path_traversal")])

    def test_dotted_names_are_not_traversal(self) -> None:
        for path in ("..hidden", "a/b..c", "...", "./a.txt", ".env"):
            with self.subTest(path=path):
                self.assertEqual(rules(f"{DIGEST}  {path}"), [])

    def test_absolute_traversal_reports_both_rules_in_rule_order(self) -> None:
        self.assertEqual(
            rules(f"{DIGEST}  /../etc/shadow"),
            [(1, "/../etc/shadow", "absolute_path"), (1, "/../etc/shadow", "path_traversal")],
        )

    def test_escaped_newline_cannot_hide_traversal(self) -> None:
        self.assertEqual(rules(f"\\{DIGEST}  x\\n/../y"), [(1, "x\n/../y", "path_traversal")])


class TestDuplicates(unittest.TestCase):
    def test_repeated_path_is_reported_on_the_later_line(self) -> None:
        report = auditChecksumManifest(f"{DIGEST}  a.txt\n{DIGEST} *a.txt\n{OTHER}  a.txt\n")
        self.assertEqual(
            [(f.line, f.rule, f.message) for f in report.findings],
            [
                (2, "duplicate_path", "path 'a.txt' repeats line 1 with same digest"),
                (3, "duplicate_path", "path 'a.txt' repeats line 1 with a different digest"),
            ],
        )
        self.assertFalse(report.ok)

    def test_equivalent_spellings_are_duplicates(self) -> None:
        text = f"{DIGEST}  dir/a.txt\n{DIGEST}  ./dir//a.txt\n{DIGEST}  dir\\a.txt\n"
        self.assertEqual(
            rules(text),
            [(2, "./dir//a.txt", "duplicate_path"), (3, "dir\\a.txt", "duplicate_path")],
        )

    def test_digest_case_is_ignored_when_comparing_duplicates(self) -> None:
        report = auditChecksumManifest(f"{DIGEST}  a.txt\n{DIGEST.upper()}  a.txt\n")
        self.assertIn("with same digest", report.findings[-1].message)

    def test_distinct_paths_are_not_duplicates(self) -> None:
        self.assertEqual(rules(f"{DIGEST}  a.txt\n{DIGEST}  A.txt\n{DIGEST}  sub/a.txt\n"), [])


class TestReport(unittest.TestCase):
    def test_findings_are_sorted_by_line_then_rule(self) -> None:
        text = "\n".join(
            [
                f"{DIGEST}  ok.txt",
                "nope",
                "XYZ  /abs/../x",
                f"{DIGEST.upper()}  ok.txt",
            ]
        )
        self.assertEqual(
            rules(text),
            [
                (2, "nope", "malformed_line"),
                (3, "/abs/../x", "invalid_digest"),
                (3, "/abs/../x", "absolute_path"),
                (3, "/abs/../x", "path_traversal"),
                (4, "ok.txt", "uppercase_digest"),
                (4, "ok.txt", "duplicate_path"),
            ],
        )

    def test_output_is_deterministic(self) -> None:
        text = f"{DIGEST}  b\n{OTHER}  a\n{DIGEST}  ../c\n{OTHER}  a\n"
        self.assertEqual(auditChecksumManifest(text), auditChecksumManifest(text))

    def test_to_dict(self) -> None:
        report = auditChecksumManifest(f"{DIGEST}  a.txt\n{DIGEST}  ../b\n")
        self.assertEqual(
            report.to_dict(),
            {
                "ok": False,
                "entries": [
                    {"line": 1, "digest": DIGEST, "path": "a.txt", "binary": False},
                    {"line": 2, "digest": DIGEST, "path": "../b", "binary": False},
                ],
                "findings": [
                    {
                        "line": 2,
                        "path": "../b",
                        "rule": "path_traversal",
                        "severity": "error",
                        "message": "path '../b' escapes the manifest directory",
                    }
                ],
            },
        )

    def test_rules_constant_lists_every_rule_once(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertIn("duplicate_path", RULES)


if __name__ == "__main__":
    unittest.main()
