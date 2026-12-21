import unittest

from repo_ready.repo_size_and_binary_auditor import (
    SIGNATURE,
    SNIFF_BYTES,
    AuditReport,
    DeliveryLimits,
    FileEntry,
    audit_repo_files,
    is_binary_blob,
    render_markdown,
)

SMALL = DeliveryLimits(max_file_bytes=100, max_binary_bytes=50, max_total_bytes=300)


class TestDeliveryLimits(unittest.TestCase):
    def test_defaults(self) -> None:
        limits = DeliveryLimits()
        self.assertEqual(limits.max_file_bytes, 5 * 1024 * 1024)
        self.assertEqual(limits.max_binary_bytes, 1024 * 1024)
        self.assertEqual(limits.max_total_bytes, 50 * 1024 * 1024)

    def test_rejects_invalid_values(self) -> None:
        for bad in (0, -1, True, 1.5, "10", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DeliveryLimits(max_file_bytes=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    DeliveryLimits(max_binary_bytes=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    DeliveryLimits(max_total_bytes=bad)  # type: ignore[arg-type]


class TestIsBinaryBlob(unittest.TestCase):
    def test_suffix_detection_is_case_insensitive(self) -> None:
        self.assertTrue(is_binary_blob("docs/Logo.PNG"))
        self.assertTrue(is_binary_blob("dist/pkg.whl"))
        self.assertFalse(is_binary_blob("src/app.py"))

    def test_null_byte_in_head(self) -> None:
        self.assertTrue(is_binary_blob("data/blob", b"abc\x00def"))
        self.assertFalse(is_binary_blob("data/notes", b"plain text"))

    def test_null_byte_beyond_sniff_window_is_ignored(self) -> None:
        head = b"a" * SNIFF_BYTES + b"\x00"
        self.assertFalse(is_binary_blob("data/blob", head))


class TestAuditRepoFiles(unittest.TestCase):
    def test_empty_inventory_is_ok(self) -> None:
        report = audit_repo_files([])
        self.assertIsInstance(report, AuditReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.visibility, "public repo")
        self.assertEqual(report.files_scanned, 0)
        self.assertEqual(report.total_bytes, 0)
        self.assertEqual(report.findings, ())

    def test_text_files_within_limits_are_ok(self) -> None:
        report = audit_repo_files(
            [FileEntry("src/a.py", 40), {"path": "README.md", "size": 60}], limits=SMALL
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.files_scanned, 2)
        self.assertEqual(report.total_bytes, 100)
        self.assertEqual(report.binary_paths, ())

    def test_oversized_text_file(self) -> None:
        report = audit_repo_files([FileEntry("data/big.csv", 101)], limits=SMALL)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual(finding.rule, "oversized-file")
        self.assertEqual(finding.severity, "error")
        self.assertEqual(finding.path, "data/big.csv")
        self.assertEqual(finding.size, 101)
        self.assertEqual(finding.limit, 100)
        self.assertIn("Graded", finding.message)

    def test_file_at_limit_is_not_flagged(self) -> None:
        report = audit_repo_files([FileEntry("data/edge.csv", 100)], limits=SMALL)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_oversized_binary(self) -> None:
        report = audit_repo_files([FileEntry("img/a.png", 51)], limits=SMALL)
        self.assertEqual([f.rule for f in report.findings], ["oversized-binary"])
        self.assertEqual(report.findings[0].limit, 50)
        self.assertFalse(report.ok)

    def test_binary_over_both_limits_reports_both(self) -> None:
        report = audit_repo_files([FileEntry("img/a.png", 150)], limits=SMALL)
        self.assertEqual(
            [f.rule for f in report.findings], ["oversized-binary", "oversized-file"]
        )

    def test_small_binary_is_warning_in_public_repo(self) -> None:
        report = audit_repo_files(
            [FileEntry("data/blob", 10, b"\x00\x01")], visibility="public repo", limits=SMALL
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.binary_paths, ("data/blob",))
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding.rule, finding.severity), ("binary-blob", "warning"))
        self.assertIsNone(finding.limit)
        self.assertIn("public repo", finding.message)

    def test_small_binary_is_notice_in_private_repo(self) -> None:
        report = audit_repo_files(
            [FileEntry("img/a.png", 10)], visibility="private repo", limits=SMALL
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.findings[0].severity, "notice")
        self.assertIn("private repo", report.findings[0].message)

    def test_total_size_limit(self) -> None:
        entries = [FileEntry(f"src/m{i}.py", 100) for i in range(4)]
        report = audit_repo_files(entries, limits=SMALL)
        self.assertFalse(report.ok)
        self.assertEqual(report.total_bytes, 400)
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding.rule, finding.path, finding.limit), ("total-size", "", 300))

    def test_findings_are_sorted_and_input_order_independent(self) -> None:
        entries = [
            FileEntry("z/big.txt", 250),
            FileEntry("a/pic.jpg", 10),
            FileEntry("m/blob.bin", 60),
        ]
        forward = audit_repo_files(entries, limits=SMALL)
        backward = audit_repo_files(list(reversed(entries)), limits=SMALL)
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(f.path, f.rule) for f in forward.findings],
            [
                ("", "total-size"),
                ("a/pic.jpg", "binary-blob"),
                ("m/blob.bin", "oversized-binary"),
                ("z/big.txt", "oversized-file"),
            ],
        )
        self.assertEqual(forward.binary_paths, ("a/pic.jpg", "m/blob.bin"))

    def test_paths_are_normalized(self) -> None:
        report = audit_repo_files([FileEntry("./src\\pkg//mod.py", 1)])
        self.assertEqual(report.to_dict()["files_scanned"], 1)
        with self.assertRaises(ValueError):
            audit_repo_files([FileEntry("src/pkg/mod.py", 1), FileEntry("./src\\pkg//mod.py", 2)])

    def test_visibility_aliases(self) -> None:
        self.assertEqual(audit_repo_files([], visibility="Private").visibility, "private repo")
        self.assertEqual(audit_repo_files([], visibility=" PUBLIC  REPO ").visibility, "public repo")

    def test_rejects_invalid_visibility(self) -> None:
        for bad in ("internal", "", None, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_repo_files([], visibility=bad)  # type: ignore[arg-type]

    def test_rejects_invalid_limits_type(self) -> None:
        with self.assertRaises(ValueError):
            audit_repo_files([], limits={"max_file_bytes": 1})  # type: ignore[arg-type]

    def test_rejects_invalid_entries_container(self) -> None:
        for bad in ("src/a.py", b"x", {"path": "a", "size": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_repo_files(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_entries(self) -> None:
        bad_entries = [
            FileEntry("", 1),
            FileEntry("   ", 1),
            FileEntry("/etc/passwd", 1),
            FileEntry("C:/tmp/a", 1),
            FileEntry("../outside.txt", 1),
            FileEntry("src/../../x", 1),
            FileEntry("./", 1),
            FileEntry("a.txt", -1),
            FileEntry("a.txt", True),
            FileEntry("a.txt", 1.0),  # type: ignore[arg-type]
            FileEntry("a.txt", 1, "text"),  # type: ignore[arg-type]
            {"path": "a.txt"},
            {"size": 1},
            ("a.txt", 1),
            None,
        ]
        for bad in bad_entries:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_repo_files([bad])  # type: ignore[list-item]

    def test_mapping_head_none_and_bytearray(self) -> None:
        report = audit_repo_files(
            [
                {"path": "a.txt", "size": 1, "head": None},
                {"path": "b", "size": 1, "head": bytearray(b"\x00")},
            ]
        )
        self.assertEqual(report.binary_paths, ("b",))

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(ValueError):
            audit_repo_files([FileEntry("a.txt", 1), {"path": "a.txt", "size": 2}])

    def test_to_dict(self) -> None:
        report = audit_repo_files([FileEntry("img/a.png", 60)], limits=SMALL)
        self.assertEqual(
            report.to_dict(),
            {
                "visibility": "public repo",
                "limits": {"max_file_bytes": 100, "max_binary_bytes": 50, "max_total_bytes": 300},
                "files_scanned": 1,
                "total_bytes": 60,
                "binary_paths": ["img/a.png"],
                "findings": [
                    {
                        "rule": "oversized-binary",
                        "severity": "error",
                        "path": "img/a.png",
                        "size": 60,
                        "limit": 50,
                        "message": "binary blob img/a.png is 60 bytes, over the Graded "
                        "binary limit of 50 bytes",
                    }
                ],
                "ok": False,
            },
        )


class TestRenderMarkdown(unittest.TestCase):
    def test_clean_report(self) -> None:
        text = render_markdown(audit_repo_files([FileEntry("a.py", 1)], visibility="private"))
        self.assertIn("- Visibility: private repo", text)
        self.assertIn("- Graded delivery status: PASS", text)
        self.assertIn("No findings", text)
        self.assertTrue(text.endswith(f"-- {SIGNATURE}\n"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_report_with_findings_is_deterministic(self) -> None:
        entries = [FileEntry("big.txt", 400), FileEntry("img/a.png", 10)]
        report = audit_repo_files(entries, limits=SMALL)
        text = render_markdown(report)
        self.assertEqual(text, render_markdown(audit_repo_files(entries[::-1], limits=SMALL)))
        self.assertIn("- Graded delivery status: FAIL", text)
        self.assertIn("| error | total-size | (total) | 410 | 300 |", text)
        self.assertIn("| error | oversized-file | big.txt | 400 | 100 |", text)
        self.assertIn("| warning | binary-blob | img/a.png | 10 | - |", text)


if __name__ == "__main__":
    unittest.main()
