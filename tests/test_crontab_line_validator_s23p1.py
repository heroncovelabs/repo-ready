import unittest
from dataclasses import FrozenInstanceError

from repo_ready import crontab_line_validator_s23p1 as validator
from repo_ready.crontab_line_validator_s23p1 import (
    MACRO_KIND,
    MACROS,
    SCHEDULE_FIELDS,
    SCHEDULE_KIND,
    CrontabFinding,
    CrontabLineReport,
    validate_crontab_line,
    validateCrontabLine,
)


def fields(report: CrontabLineReport) -> list[str]:
    return [finding.field for finding in report.findings]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in validator.__all__:
            self.assertTrue(hasattr(validator, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(validate_crontab_line, validateCrontabLine)

    def test_constants(self) -> None:
        self.assertEqual(MACROS, ("@hourly", "@daily"))
        self.assertEqual(
            SCHEDULE_FIELDS,
            (
                ("minute", 0, 59),
                ("hour", 0, 23),
                ("day_of_month", 1, 31),
                ("month", 1, 12),
                ("day_of_week", 0, 7),
            ),
        )


class TestMacros(unittest.TestCase):
    def test_valid_macros(self) -> None:
        for line in ["@daily /usr/bin/backup", "@hourly echo hi", "  @daily   run  --now  "]:
            with self.subTest(line=line):
                report = validateCrontabLine(line)
                self.assertEqual(report.kind, MACRO_KIND)
                self.assertEqual(report.findings, ())
                self.assertTrue(report.ok)

    def test_unsupported_macro(self) -> None:
        report = validateCrontabLine("@weekly /usr/bin/x")
        self.assertEqual(report.kind, "")
        self.assertEqual(fields(report), ["schedule"])
        self.assertFalse(report.ok)

    def test_macro_without_command(self) -> None:
        report = validateCrontabLine("@daily")
        self.assertEqual(report.kind, "")
        self.assertEqual(fields(report), ["command"])

    def test_macro_with_only_whitespace_command(self) -> None:
        report = validateCrontabLine("@hourly    ")
        self.assertEqual(fields(report), ["command"])


class TestSchedules(unittest.TestCase):
    def test_valid_schedules(self) -> None:
        for line in [
            "0 0 1 1 0 /bin/true",
            "59 23 31 12 7 run",
            "*/5 * * * * run",
            "0,30 9-17 1-15/2 */3 1-5 run",
        ]:
            with self.subTest(line=line):
                report = validateCrontabLine(line)
                self.assertEqual(report.kind, SCHEDULE_KIND)
                self.assertEqual(report.findings, ())

    def test_day_names_are_not_supported(self) -> None:
        report = validateCrontabLine("0,30 9-17 1-15/2 */3 MON-FRI run")
        self.assertEqual(report.kind, "")
        self.assertEqual(fields(report), ["day_of_week"])

    def test_boundaries_are_inclusive(self) -> None:
        self.assertEqual(validateCrontabLine("0 0 1 1 0 x").kind, SCHEDULE_KIND)
        self.assertEqual(validateCrontabLine("59 23 31 12 7 x").kind, SCHEDULE_KIND)

    def test_out_of_range_each_field(self) -> None:
        cases = {
            "60 * * * * x": "minute",
            "* 24 * * * x": "hour",
            "* * 0 * * x": "day_of_month",
            "* * 32 * * x": "day_of_month",
            "* * * 0 * x": "month",
            "* * * 13 * x": "month",
            "* * * * 8 x": "day_of_week",
        }
        for line, field in cases.items():
            with self.subTest(line=line):
                report = validateCrontabLine(line)
                self.assertEqual(report.kind, "")
                self.assertEqual(fields(report), [field])

    def test_out_of_range_inside_list_and_range(self) -> None:
        self.assertEqual(fields(validateCrontabLine("0,61 * * * * x")), ["minute"])
        self.assertEqual(fields(validateCrontabLine("* 20-25 * * * x")), ["hour"])
        self.assertEqual(fields(validateCrontabLine("* * * * 5-9 x")), ["day_of_week"])

    def test_step_range_out_of_bounds(self) -> None:
        self.assertEqual(fields(validateCrontabLine("60/5 * * * * x")), ["minute"])
        self.assertEqual(validateCrontabLine("5/70 * * * * x").kind, SCHEDULE_KIND)

    def test_descending_range_rejected(self) -> None:
        report = validateCrontabLine("* 17-9 * * * x")
        self.assertEqual(fields(report), ["hour"])
        self.assertIn("descending", report.findings[0].message)

    def test_invalid_step(self) -> None:
        for step in ["*/0", "*/x", "*/-1", "*/"]:
            with self.subTest(step=step):
                self.assertEqual(fields(validateCrontabLine(f"{step} * * * * x")), ["minute"])

    def test_malformed_values(self) -> None:
        for token in ["-5", "5-", "a", "1.5", "*-5", ","]:
            with self.subTest(token=token):
                report = validateCrontabLine(f"{token} * * * * x")
                self.assertEqual(fields(report), ["minute"])

    def test_empty_list_item(self) -> None:
        self.assertEqual(fields(validateCrontabLine("1,,2 * * * * x")), ["minute"])
        self.assertEqual(fields(validateCrontabLine("1, * * * * x")), ["minute"])

    def test_each_invalid_field_reported_once(self) -> None:
        report = validateCrontabLine("99 99 99 99 99 x")
        self.assertEqual(
            fields(report), ["minute", "hour", "day_of_month", "month", "day_of_week"]
        )
        self.assertEqual(report.kind, "")

    def test_step_with_wildcard_range_not_checked_against_high(self) -> None:
        self.assertEqual(validateCrontabLine("*/15 */2 1/10 1/6 0/7 x").kind, SCHEDULE_KIND)


class TestTooFewFields(unittest.TestCase):
    def test_four_fields_rejected(self) -> None:
        report = validateCrontabLine("* * * *")
        self.assertEqual(report.kind, "")
        self.assertEqual(fields(report), ["line"])
        self.assertIn("expected 5 schedule fields, got 4", report.findings[0].message)

    def test_five_fields_without_command(self) -> None:
        report = validateCrontabLine("* * * * *")
        self.assertEqual(fields(report), ["command"])

    def test_single_token(self) -> None:
        self.assertEqual(fields(validateCrontabLine("hello")), ["line"])


class TestEmptyAndComments(unittest.TestCase):
    def test_empty_line(self) -> None:
        for line in ["", "   ", "\t"]:
            with self.subTest(line=repr(line)):
                report = validateCrontabLine(line)
                self.assertEqual(report.kind, "")
                self.assertEqual(fields(report), ["line"])

    def test_comment_line(self) -> None:
        report = validateCrontabLine("# 0 0 * * * x")
        self.assertEqual(report.kind, "")
        self.assertEqual(fields(report), ["line"])

    def test_non_string_rejected(self) -> None:
        for value in [None, b"@daily x", 5]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validateCrontabLine(value)  # type: ignore[arg-type]


class TestRecords(unittest.TestCase):
    def test_findings_are_frozen(self) -> None:
        report = validateCrontabLine("@daily")
        with self.assertRaises(FrozenInstanceError):
            report.kind = MACRO_KIND  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].field = "x"  # type: ignore[misc]

    def test_finding_shape(self) -> None:
        self.assertEqual(
            validateCrontabLine("60 * * * * x").findings,
            (CrontabFinding("minute", "minute: value out of range 0-59 in '60'"),),
        )

    def test_command_not_echoed(self) -> None:
        report = validateCrontabLine("99 * * * * secret-token-123")
        for finding in report.findings:
            self.assertNotIn("secret-token-123", finding.message)


if __name__ == "__main__":
    unittest.main()
