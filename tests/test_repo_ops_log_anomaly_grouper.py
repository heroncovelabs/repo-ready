import unittest

from repo_ready.repo_ops_log_anomaly_grouper import (
    HEX_PLACEHOLDER,
    REPORT_FOOTER,
    SIGNATURE_LENGTH,
    TS_PLACEHOLDER,
    UUID_PLACEHOLDER,
    AnomalyGroup,
    format_report,
    group_anomalies,
    is_default_anomaly,
    normalize_line,
    signature_of,
)

PUBLIC_REPO_LOG = """\
2026-03-01T10:00:00Z INFO public repo sync started
2026-03-01T10:00:01.123Z ERROR request 3f2a9c1d failed for public repo
2026-03-01T10:00:05+02:00 WARN cache miss for key 0x7ffe12ab
2026-03-01T10:01:02.999Z ERROR request 9b8e7d6c failed for public repo

2026-03-01T10:02:00Z WARN cache miss for key 0x00aa01
2026-03-01T10:03:00Z ERROR request a1b2c3d4e5 failed for public repo
2026-03-01T10:04:00Z INFO Graded check finished
"""


class TestNormalizeLine(unittest.TestCase):
    def test_iso_timestamps_with_fraction_and_offset(self) -> None:
        self.assertEqual(
            normalize_line("2026-03-01T10:00:01.123+05:30 boom"), f"{TS_PLACEHOLDER} boom"
        )
        self.assertEqual(
            normalize_line("2026-03-01 10:00:01,5 boom"), f"{TS_PLACEHOLDER} boom"
        )
        self.assertEqual(normalize_line("at 2026-03-01Z"), "at 2026-03-01Z")

    def test_date_only_and_clock_time(self) -> None:
        self.assertEqual(normalize_line("on 2026-03-01 at 12:34:56.789"), "on <TS> at <TS>")

    def test_syslog_timestamp(self) -> None:
        self.assertEqual(
            normalize_line("Mar  1 09:15:02 host sshd: error"), "<TS> host sshd: error"
        )

    def test_uuid_any_case(self) -> None:
        line = "job 123E4567-e89b-12d3-a456-426614174000 failed"
        self.assertEqual(normalize_line(line), f"job {UUID_PLACEHOLDER} failed")

    def test_prefixed_and_bare_hex(self) -> None:
        self.assertEqual(
            normalize_line("segfault at 0xDEADbeef in commit 4f9c2e1a7b"),
            f"segfault at {HEX_PLACEHOLDER} in commit {HEX_PLACEHOLDER}",
        )

    def test_short_hex_and_plain_words_are_kept(self) -> None:
        line = "deadbeef cafe 1a2b3c ok facade00"
        self.assertEqual(normalize_line(line), f"deadbeef cafe 1a2b3c ok {HEX_PLACEHOLDER}")

    def test_hex_inside_identifier_is_kept(self) -> None:
        self.assertEqual(normalize_line("token_abc12345678"), "token_abc12345678")

    def test_whitespace_collapsed_and_stripped(self) -> None:
        self.assertEqual(normalize_line("  ERROR \t private repo   down \n"), "ERROR private repo down")

    def test_empty_line(self) -> None:
        self.assertEqual(normalize_line(""), "")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 42, b"ERROR"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    normalize_line(bad)  # type: ignore[arg-type]

    def test_idempotent(self) -> None:
        once = normalize_line("2026-03-01T10:00:00Z ERROR id 0x1f 9abc12345def")
        self.assertEqual(normalize_line(once), once)


class TestSignature(unittest.TestCase):
    def test_same_signature_despite_volatile_details(self) -> None:
        first = signature_of("2026-03-01T10:00:00Z ERROR request 3f2a9c1d failed")
        second = signature_of("2027-12-31T23:59:59Z ERROR request 9b8e7d6c failed")
        self.assertEqual(first, second)
        self.assertEqual(len(first), SIGNATURE_LENGTH)
        self.assertTrue(all(ch in "0123456789abcdef" for ch in first))

    def test_different_messages_differ(self) -> None:
        self.assertNotEqual(
            signature_of("ERROR private repo clone failed"),
            signature_of("ERROR public repo clone failed"),
        )

    def test_stable_across_calls(self) -> None:
        line = "WARN Graded run 0xabc retried"
        self.assertEqual(signature_of(line), signature_of(line))


class TestIsDefaultAnomaly(unittest.TestCase):
    def test_matches_levels_and_exceptions(self) -> None:
        for line in (
            "ERROR x",
            "warning: disk low",
            "FATAL boom",
            "Traceback (most recent call last):",
            "ValueError: bad",
            "raised RuntimeException",
        ):
            with self.subTest(line=line):
                self.assertTrue(is_default_anomaly(line))

    def test_ignores_routine_lines(self) -> None:
        for line in ("INFO public repo ready", "DEBUG terror-free", "errors=0"):
            with self.subTest(line=line):
                self.assertFalse(is_default_anomaly(line))


class TestGroupAnomalies(unittest.TestCase):
    def test_groups_recurring_anomalies(self) -> None:
        groups = group_anomalies(PUBLIC_REPO_LOG)
        self.assertEqual(len(groups), 2)
        request, cache = groups
        self.assertEqual(request.count, 3)
        self.assertEqual(request.line_numbers, (2, 4, 7))
        self.assertEqual(request.first_line, 2)
        self.assertEqual(
            request.template, f"{TS_PLACEHOLDER} ERROR request {HEX_PLACEHOLDER} failed for public repo"
        )
        self.assertEqual(
            request.sample, "2026-03-01T10:00:01.123Z ERROR request 3f2a9c1d failed for public repo"
        )
        self.assertEqual(request.signature, signature_of(request.sample))
        self.assertEqual(cache.count, 2)
        self.assertEqual(cache.line_numbers, (3, 6))
        self.assertEqual(cache.template, f"{TS_PLACEHOLDER} WARN cache miss for key {HEX_PLACEHOLDER}")

    def test_accepts_iterable_of_lines(self) -> None:
        lines = PUBLIC_REPO_LOG.splitlines()
        self.assertEqual(group_anomalies(lines), group_anomalies(PUBLIC_REPO_LOG))
        self.assertEqual(group_anomalies(iter(lines)), group_anomalies(PUBLIC_REPO_LOG))

    def test_deterministic(self) -> None:
        self.assertEqual(group_anomalies(PUBLIC_REPO_LOG), group_anomalies(PUBLIC_REPO_LOG))

    def test_ties_ordered_by_first_occurrence(self) -> None:
        log = ["ERROR beta", "ERROR alpha", "ERROR beta", "ERROR alpha"]
        groups = group_anomalies(log)
        self.assertEqual([g.template for g in groups], ["ERROR beta", "ERROR alpha"])

    def test_min_count_filters_singletons(self) -> None:
        log = ["ERROR once", "ERROR twice", "ERROR twice"]
        groups = group_anomalies(log, min_count=2)
        self.assertEqual([(g.template, g.count) for g in groups], [("ERROR twice", 2)])
        self.assertEqual(group_anomalies(log, min_count=3), [])

    def test_custom_predicate(self) -> None:
        log = ["private repo timeout 0x01", "public repo ok", "private repo timeout 0x02"]
        groups = group_anomalies(log, is_anomaly=lambda line: "timeout" in line)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].template, f"private repo timeout {HEX_PLACEHOLDER}")
        self.assertEqual(groups[0].line_numbers, (1, 3))

    def test_blank_lines_skipped_even_with_permissive_predicate(self) -> None:
        groups = group_anomalies(["", "   ", "x"], is_anomaly=lambda line: True)
        self.assertEqual([(g.template, g.line_numbers) for g in groups], [("x", (3,))])

    def test_empty_and_clean_logs(self) -> None:
        self.assertEqual(group_anomalies(""), [])
        self.assertEqual(group_anomalies([]), [])
        self.assertEqual(group_anomalies("INFO all good\nDEBUG fine\n"), [])

    def test_sample_is_truncated(self) -> None:
        groups = group_anomalies(["ERROR " + "x" * 500])
        self.assertEqual(len(groups[0].sample), 200)

    def test_invalid_min_count(self) -> None:
        with self.assertRaises(ValueError):
            group_anomalies("ERROR x", min_count=0)
        for bad in (True, 1.5, "2"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    group_anomalies("ERROR x", min_count=bad)  # type: ignore[arg-type]

    def test_invalid_log_input(self) -> None:
        with self.assertRaises(TypeError):
            group_anomalies(b"ERROR x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            group_anomalies(["ERROR x", 7])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            group_anomalies(None)  # type: ignore[arg-type]

    def test_invalid_predicate(self) -> None:
        with self.assertRaises(TypeError):
            group_anomalies("ERROR x", is_anomaly="ERROR")  # type: ignore[arg-type]


class TestFormatReport(unittest.TestCase):
    def test_renders_table_with_footer(self) -> None:
        groups = group_anomalies(PUBLIC_REPO_LOG)
        report = format_report(groups, title="Graded log anomalies")
        lines = report.splitlines()
        self.assertEqual(lines[0], "## Graded log anomalies")
        self.assertIn("| Signature | Count | First line | Template |", lines)
        self.assertIn(
            f"| `{groups[0].signature}` | 3 | 2 | `<TS> ERROR request <HEX> failed for public repo` |",
            lines,
        )
        self.assertEqual(lines[-1], REPORT_FOOTER)
        self.assertIn("The Ormas team", REPORT_FOOTER)
        self.assertTrue(report.endswith("\n"))

    def test_empty_report(self) -> None:
        report = format_report([])
        self.assertEqual(
            report, f"## Log anomalies\n\nNo recurring anomalies found.\n\n{REPORT_FOOTER}\n"
        )

    def test_escapes_pipes(self) -> None:
        group = AnomalyGroup(
            signature="abc", template="ERROR a | b", count=1, line_numbers=(1,), sample="ERROR a | b"
        )
        self.assertIn("`ERROR a \\| b`", format_report([group]))


if __name__ == "__main__":
    unittest.main()
