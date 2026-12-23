import unittest

from repo_ready import crontab_line_validator_a23p1 as module
from repo_ready.crontab_line_validator_a23p1 import (
    FIELD_NAMES,
    FIELD_RANGES,
    MACROS,
    CrontabLineResult,
    validateCrontabLine,
    validate_crontab_line,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(validate_crontab_line, validateCrontabLine)

    def test_constants(self) -> None:
        self.assertEqual(MACROS, ("@hourly", "@daily"))
        self.assertEqual(FIELD_NAMES, ("minute", "hour", "day-of-month", "month", "day-of-week"))
        self.assertEqual(FIELD_RANGES, ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7)))


class TestMacros(unittest.TestCase):
    def test_daily_macro(self) -> None:
        result = validateCrontabLine("@daily /usr/bin/backup --full")
        self.assertEqual(result, CrontabLineResult("@daily /usr/bin/backup --full", "@daily", "/usr/bin/backup --full", ()))
        self.assertTrue(result.ok)

    def test_hourly_macro_with_extra_spaces(self) -> None:
        result = validateCrontabLine("   @hourly    echo  hi   ")
        self.assertEqual(result.schedule, "@hourly")
        self.assertEqual(result.command, "echo  hi")
        self.assertTrue(result.ok)

    def test_unsupported_macro(self) -> None:
        result = validateCrontabLine("@weekly job")
        self.assertEqual(result.errors, ("unsupported macro: @weekly",))
        self.assertFalse(result.ok)

    def test_macro_without_command(self) -> None:
        result = validateCrontabLine("@daily")
        self.assertEqual(result.errors, ("missing command",))
        self.assertEqual(result.command, "")

    def test_unsupported_macro_without_command_reports_both(self) -> None:
        result = validateCrontabLine("@reboot")
        self.assertEqual(result.errors, ("unsupported macro: @reboot", "missing command"))


class TestFiveFieldSchedules(unittest.TestCase):
    def test_valid_schedule_with_steps_and_ranges(self) -> None:
        result = validateCrontabLine("*/15 9-17 * * 1-5 /usr/bin/job --flag")
        self.assertTrue(result.ok)
        self.assertEqual(result.schedule, "*/15 9-17 * * 1-5")
        self.assertEqual(result.command, "/usr/bin/job --flag")

    def test_lists_and_step_on_range(self) -> None:
        result = validateCrontabLine("0,30 0-23/2 1,15 6-12 0,6 run")
        self.assertTrue(result.ok)

    def test_boundaries_accepted(self) -> None:
        for line in ("0 0 1 1 0 c", "59 23 31 12 7 c", "59/1 23-23 31 12 0-7 c", "5/10 3 */31 * * c"):
            with self.subTest(line=line):
                self.assertTrue(validateCrontabLine(line).ok)

    def test_sunday_as_zero_and_seven(self) -> None:
        self.assertTrue(validateCrontabLine("0 0 * * 0 c").ok)
        self.assertTrue(validateCrontabLine("0 0 * * 7 c").ok)

    def test_leading_zeros_are_numeric(self) -> None:
        self.assertTrue(validateCrontabLine("007 08 * * * c").ok)

    def test_minute_out_of_range(self) -> None:
        result = validateCrontabLine("60 * * * * cmd")
        self.assertEqual(result.errors, ("minute: value out of range 0-59 in '60'",))

    def test_hour_out_of_range(self) -> None:
        result = validateCrontabLine("0 24 * * * cmd")
        self.assertEqual(result.errors, ("hour: value out of range 0-23 in '24'",))

    def test_day_of_month_zero_rejected(self) -> None:
        result = validateCrontabLine("0 0 0 * * cmd")
        self.assertEqual(result.errors, ("day-of-month: value out of range 1-31 in '0'",))

    def test_month_out_of_range(self) -> None:
        result = validateCrontabLine("0 0 1 13 * cmd")
        self.assertEqual(result.errors, ("month: value out of range 1-12 in '13'",))

    def test_day_of_week_eight_rejected(self) -> None:
        result = validateCrontabLine("0 0 * * 8 cmd")
        self.assertEqual(result.errors, ("day-of-week: value out of range 0-7 in '8'",))

    def test_step_range_out_of_bounds(self) -> None:
        result = validateCrontabLine("60/5 * * * * c")
        self.assertEqual(result.errors, ("minute: value out of range 0-59 in '60/5'",))

    def test_descending_range(self) -> None:
        result = validateCrontabLine("5-3 * * * * c")
        self.assertEqual(result.errors, ("minute: descending range '5-3'",))

    def test_zero_step_rejected(self) -> None:
        result = validateCrontabLine("*/0 * * * * c")
        self.assertEqual(result.errors, ("minute: step must be at least 1",))

    def test_invalid_step_text(self) -> None:
        result = validateCrontabLine("*/x * * * * c")
        self.assertEqual(result.errors, ("minute: invalid step 'x'",))

    def test_empty_list_entry(self) -> None:
        result = validateCrontabLine("1,,2 * * * * c")
        self.assertEqual(result.errors, ("minute: empty list entry",))

    def test_non_numeric_value(self) -> None:
        result = validateCrontabLine("1-x * * * * c")
        self.assertEqual(result.errors, ("minute: invalid value '1-x'",))

    def test_negative_value_rejected(self) -> None:
        result = validateCrontabLine("-1 * * * * c")
        self.assertEqual(result.errors, ("minute: invalid value '-1'",))

    def test_weekday_name_rejected(self) -> None:
        result = validateCrontabLine("0 0 * * MON c")
        self.assertEqual(result.errors, ("day-of-week: invalid value 'MON'",))

    def test_multiple_field_errors_reported_in_field_order(self) -> None:
        result = validateCrontabLine("99 99 99 99 99 c")
        self.assertEqual(
            result.errors,
            (
                "minute: value out of range 0-59 in '99'",
                "hour: value out of range 0-23 in '99'",
                "day-of-month: value out of range 1-31 in '99'",
                "month: value out of range 1-12 in '99'",
                "day-of-week: value out of range 0-7 in '99'",
            ),
        )


class TestMissingPieces(unittest.TestCase):
    def test_four_fields_rejected(self) -> None:
        result = validateCrontabLine("0 0 * cmd")
        self.assertEqual(result.errors, ("expected 5 schedule fields, got 4",))
        self.assertEqual((result.schedule, result.command), ("", ""))

    def test_five_fields_without_command(self) -> None:
        result = validateCrontabLine("0 0 * * *")
        self.assertEqual(result.errors, ("missing command",))

    def test_command_in_day_of_week_position(self) -> None:
        result = validateCrontabLine("0 0 * * cmd")
        self.assertEqual(result.errors, ("day-of-week: invalid value 'cmd'", "missing command"))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 5, ["0 0 * * * c"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validateCrontabLine(value)  # type: ignore[arg-type]

    def test_empty_and_blank_rejected(self) -> None:
        for value in ("", "   \t "):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    validateCrontabLine(value)

    def test_comment_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validateCrontabLine("  # nightly job")

    def test_multiple_lines_rejected(self) -> None:
        for value in ("@daily a\n@hourly b", "@daily a\r"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    validateCrontabLine(value)


class TestRecords(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = validateCrontabLine("@daily c")
        with self.assertRaises(AttributeError):
            result.command = "x"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        line = "*/5 * * * 1-5 job"
        self.assertEqual(validateCrontabLine(line), validateCrontabLine(line))


if __name__ == "__main__":
    unittest.main()
