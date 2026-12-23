import unittest

from repo_ready.checksum_manifest_auditor_m23p1 import (
    RULES,
    ManifestEntry,
    ManifestFinding,
    auditChecksumManifest,
)

D1 = "a" * 64
D2 = "0123456789abcdef" * 4


def _rules(result: dict) -> list[tuple[int, str, str]]:
    return [(f.line, f.path, f.rule) for f in result["findings"]]


class TestAuditChecksumManifest(unittest.TestCase):
    def test_valid_text_and_binary_mode_entries(self) -> None:
        text = f"{D1}  README.md\n{D2} *bin/tool.exe\n"
        result = auditChecksumManifest(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["entries"],
            [
                ManifestEntry(1, D1, "README.md", False),
                ManifestEntry(2, D2, "bin/tool.exe", True),
            ],
        )
        self.assertEqual(
            result["summary"],
            {"lines": 2, "entries": 2, "findings": 0, "ok": True},
        )

    def test_empty_and_blank_lines(self) -> None:
        result = auditChecksumManifest("")
        self.assertEqual(result["entries"], [])
        self.assertEqual(result["summary"], {"lines": 0, "entries": 0, "findings": 0, "ok": True})
        result = auditChecksumManifest(f"\n   \n{D1}  a.txt\n\n")
        self.assertEqual(result["entries"], [ManifestEntry(3, D1, "a.txt", False)])
        self.assertEqual(result["summary"]["lines"], 1)

    def test_uppercase_digest_is_normalised(self) -> None:
        result = auditChecksumManifest(f"{D1.upper()}  a.txt\n")
        self.assertEqual(result["entries"][0].digest, D1)
        self.assertTrue(result["summary"]["ok"])

    def test_crlf_line_endings(self) -> None:
        result = auditChecksumManifest(f"{D1}  a.txt\r\n{D2}  b.txt\r\n")
        self.assertEqual([e.path for e in result["entries"]], ["a.txt", "b.txt"])

    def test_path_with_spaces_is_kept_whole(self) -> None:
        result = auditChecksumManifest(f"{D1}  my docs/file name.txt\n")
        self.assertEqual(result["entries"][0].path, "my docs/file name.txt")

    def test_malformed_lines(self) -> None:
        text = f"just-some-text\n{D1} no-double-space\n{D1}  \n{D1}\n"
        result = auditChecksumManifest(text)
        self.assertEqual(
            _rules(result),
            [(1, "", "malformed_line"), (2, "", "malformed_line"), (3, "", "malformed_line"), (4, "", "malformed_line")],
        )
        self.assertEqual(result["entries"], [])
        self.assertFalse(result["summary"]["ok"])
        self.assertEqual(result["summary"]["lines"], 4)

    def test_invalid_digest_lengths_and_characters(self) -> None:
        text = f"{'a' * 63}  short.txt\n{'a' * 65}  long.txt\n{'g' * 64}  nothex.txt\n"
        result = auditChecksumManifest(text)
        self.assertEqual(
            _rules(result),
            [(1, "short.txt", "invalid_digest"), (2, "long.txt", "invalid_digest"), (3, "nothex.txt", "invalid_digest")],
        )
        self.assertEqual(result["entries"], [])

    def test_absolute_paths_are_unsafe(self) -> None:
        text = f"{D1}  /etc/passwd\n{D1}  \\\\server\\share\n{D1}  C:/Windows/x.dll\n"
        result = auditChecksumManifest(text)
        self.assertEqual(
            _rules(result),
            [
                (1, "/etc/passwd", "unsafe_path"),
                (2, "\\\\server\\share", "unsafe_path"),
                (3, "C:/Windows/x.dll", "unsafe_path"),
            ],
        )

    def test_parent_traversal_is_unsafe(self) -> None:
        text = f"{D1}  ../secret\n{D1}  a/../../etc\n{D1}  dir\\..\\..\\x\n{D1}  a/..b/c\n"
        result = auditChecksumManifest(text)
        self.assertEqual(
            [(f.line, f.rule) for f in result["findings"]],
            [(1, "unsafe_path"), (2, "unsafe_path"), (3, "unsafe_path")],
        )
        self.assertEqual([e.path for e in result["entries"]], ["a/..b/c"])

    def test_nul_in_path_is_unsafe(self) -> None:
        result = auditChecksumManifest(f"{D1}  a\x00b\n")
        self.assertEqual(_rules(result), [(1, "a\x00b", "unsafe_path")])

    def test_duplicate_path_reports_later_line(self) -> None:
        text = f"{D1}  a.txt\n{D2}  b.txt\n{D2}  a.txt\n"
        result = auditChecksumManifest(text)
        self.assertEqual(_rules(result), [(3, "a.txt", "duplicate_path")])
        self.assertIn("line 1", result["findings"][0].message)
        self.assertEqual([e.path for e in result["entries"]], ["a.txt", "b.txt"])

    def test_duplicate_is_case_sensitive_and_mode_independent(self) -> None:
        text = f"{D1}  A.txt\n{D1} *a.txt\n{D1} *A.txt\n"
        result = auditChecksumManifest(text)
        self.assertEqual(_rules(result), [(3, "A.txt", "duplicate_path")])

    def test_one_line_can_have_several_findings_in_rule_order(self) -> None:
        text = f"{D1}  x.txt\n{'z' * 64}  /abs/x.txt\n"
        result = auditChecksumManifest(text)
        self.assertEqual(_rules(result), [(2, "/abs/x.txt", "invalid_digest"), (2, "/abs/x.txt", "unsafe_path")])
        self.assertEqual(
            [f.rule for f in result["findings"]],
            ["invalid_digest", "unsafe_path"],
        )

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = f"{'b' * 10}  dup.txt\n{D1}  dup.txt\n{D1}  dup.txt\n"
        result = auditChecksumManifest(text)
        self.assertEqual(
            [(f.line, f.rule) for f in result["findings"]],
            [(1, "invalid_digest"), (2, "duplicate_path"), (3, "duplicate_path")],
        )
        self.assertEqual(result["summary"]["findings"], 3)

    def test_finding_and_entry_to_dict(self) -> None:
        result = auditChecksumManifest(f"{D1}  a.txt\n{D1}  a.txt\n")
        self.assertEqual(
            result["entries"][0].to_dict(),
            {"line": 1, "digest": D1, "path": "a.txt", "binary": False},
        )
        finding = result["findings"][0]
        self.assertIsInstance(finding, ManifestFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "line": 2,
                "path": "a.txt",
                "rule": "duplicate_path",
                "severity": "error",
                "message": "path 'a.txt' already listed on line 1",
            },
        )

    def test_output_is_deterministic(self) -> None:
        text = f"bad\n{D1}  ../x\n{D1}  ../x\n"
        self.assertEqual(auditChecksumManifest(text), auditChecksumManifest(text))

    def test_public_constants(self) -> None:
        self.assertEqual(RULES, ("malformed_line", "invalid_digest", "unsafe_path", "duplicate_path"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            auditChecksumManifest(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            auditChecksumManifest(b"data")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
