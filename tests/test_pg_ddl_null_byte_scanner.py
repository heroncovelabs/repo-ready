import unittest

from repo_ready.pg_ddl_null_byte_scanner import (
    INVALID_UTF8,
    NUL_BYTE,
    FieldFinding,
    ScanReport,
    format_report,
    scan_field,
    scan_rows,
)


class TestScanField(unittest.TestCase):
    def test_clean_str_and_bytes(self) -> None:
        self.assertEqual(scan_field("public repo café"), [])
        self.assertEqual(scan_field("private repo café".encode("utf-8")), [])
        self.assertEqual(scan_field(""), [])
        self.assertEqual(scan_field(b""), [])

    def test_nul_characters_in_str(self) -> None:
        self.assertEqual(
            scan_field("a\x00b\x00"),
            [
                (NUL_BYTE, 1, "NUL character U+0000"),
                (NUL_BYTE, 3, "NUL character U+0000"),
            ],
        )

    def test_lone_surrogate_in_str(self) -> None:
        self.assertEqual(
            scan_field("ok\udcff"),
            [(INVALID_UTF8, 2, "lone surrogate U+DCFF")],
        )

    def test_nul_bytes_in_bytes(self) -> None:
        self.assertEqual(
            scan_field(b"\x00Graded\x00"),
            [(NUL_BYTE, 0, "NUL byte 0x00"), (NUL_BYTE, 7, "NUL byte 0x00")],
        )

    def test_invalid_utf8_sequences_in_bytes(self) -> None:
        self.assertEqual(
            scan_field(b"ab\xffcd\xc3"),
            [
                (INVALID_UTF8, 2, "invalid UTF-8 bytes ff"),
                (INVALID_UTF8, 5, "invalid UTF-8 bytes c3"),
            ],
        )

    def test_overlong_and_surrogate_encodings_rejected(self) -> None:
        self.assertEqual(scan_field(b"\xc0\x80")[0][0], INVALID_UTF8)
        self.assertEqual(scan_field(b"\xed\xa0\x80")[0][0], INVALID_UTF8)

    def test_mixed_issues_sorted_by_offset(self) -> None:
        self.assertEqual(
            [(kind, offset) for kind, offset, _ in scan_field(bytearray(b"\xfe\x00x\x80"))],
            [(INVALID_UTF8, 0), (NUL_BYTE, 1), (INVALID_UTF8, 3)],
        )

    def test_unsupported_type_raises(self) -> None:
        for value in (None, 5, 1.5, ["x"], memoryview(b"x")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    scan_field(value)  # type: ignore[arg-type]


class TestScanRows(unittest.TestCase):
    def test_clean_rows_report_ok(self) -> None:
        report = scan_rows(
            [
                {"name": "public repo", "stars": 3, "archived": False},
                {"name": "private repo", "notes": None, "score": 0.5},
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.rows_scanned, 2)
        self.assertEqual(report.fields_scanned, 2)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.counts(), {INVALID_UTF8: 0, NUL_BYTE: 0})

    def test_findings_ordered_by_row_column_offset(self) -> None:
        report = scan_rows(
            [
                {"z_col": "a\x00", "a_col": b"\xff"},
                {"name": "Graded"},
                {"name": b"x\x00\x00"},
            ]
        )
        self.assertFalse(report.ok)
        self.assertEqual(
            report.findings,
            (
                FieldFinding(0, "a_col", INVALID_UTF8, 0, "invalid UTF-8 bytes ff"),
                FieldFinding(0, "z_col", NUL_BYTE, 1, "NUL character U+0000"),
                FieldFinding(2, "name", NUL_BYTE, 1, "NUL byte 0x00"),
                FieldFinding(2, "name", NUL_BYTE, 2, "NUL byte 0x00"),
            ),
        )
        self.assertEqual(report.counts(), {INVALID_UTF8: 1, NUL_BYTE: 3})

    def test_accepts_generator_and_empty_input(self) -> None:
        report = scan_rows(row for row in [{"a": "x"}])
        self.assertEqual(report.rows_scanned, 1)
        empty = scan_rows([])
        self.assertTrue(empty.ok)
        self.assertEqual((empty.rows_scanned, empty.fields_scanned), (0, 0))

    def test_deterministic_across_runs(self) -> None:
        rows = [{"b": "\x00", "a": b"\x80"}, {"c": "\udc80"}]
        self.assertEqual(scan_rows(rows), scan_rows(rows))
        self.assertEqual(scan_rows(rows).to_dict(), scan_rows(list(rows)).to_dict())

    def test_to_dict(self) -> None:
        report = scan_rows([{"title": "x\x00"}])
        self.assertEqual(
            report.to_dict(),
            {
                "rows_scanned": 1,
                "fields_scanned": 1,
                "counts": {INVALID_UTF8: 0, NUL_BYTE: 1},
                "findings": [
                    {
                        "row": 0,
                        "column": "title",
                        "kind": NUL_BYTE,
                        "offset": 1,
                        "detail": "NUL character U+0000",
                    }
                ],
                "ok": False,
            },
        )

    def test_rejects_single_value_instead_of_rows(self) -> None:
        for rows in ("text", b"bytes", bytearray(b"x"), {"a": "b"}):
            with self.subTest(rows=rows):
                with self.assertRaises(TypeError):
                    scan_rows(rows)  # type: ignore[arg-type]

    def test_rejects_non_mapping_row(self) -> None:
        with self.assertRaisesRegex(TypeError, "row 1 must be a mapping"):
            scan_rows([{"a": "x"}, ["a", "x"]])  # type: ignore[list-item]

    def test_rejects_non_str_column_name(self) -> None:
        with self.assertRaisesRegex(TypeError, "column names must be str"):
            scan_rows([{1: "x"}])  # type: ignore[dict-item]

    def test_rejects_unsupported_value_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "column 'tags' has unsupported type list"):
            scan_rows([{"tags": ["public repo"]}])


class TestFormatReport(unittest.TestCase):
    def test_ok_report(self) -> None:
        report = ScanReport(rows_scanned=1, fields_scanned=1, findings=())
        self.assertEqual(
            format_report(report),
            "PostgreSQL import text scan: OK\n"
            "rows scanned: 1, fields scanned: 1\n"
            "NUL bytes: 0, invalid UTF-8: 0\n",
        )

    def test_failing_report(self) -> None:
        report = scan_rows([{"repo": b"private\x00repo\xff"}])
        self.assertEqual(
            format_report(report),
            "PostgreSQL import text scan: FAIL\n"
            "rows scanned: 1, fields scanned: 1\n"
            "NUL bytes: 1, invalid UTF-8: 1\n"
            "row 0 column repo offset 7: nul_byte (NUL byte 0x00)\n"
            "row 0 column repo offset 12: invalid_utf8 (invalid UTF-8 bytes ff)\n",
        )


if __name__ == "__main__":
    unittest.main()
