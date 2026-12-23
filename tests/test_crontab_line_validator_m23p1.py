import unittest

from repo_ready.crontab_line_validator_m23p1 import (
    FIELD_SPECS,
    MACROS,
    CrontabEntry,
    CrontabLineError,
    parse_crontab_line,
    parse_field,
    validate_crontab_line,
)

MINUTE, HOUR, DAY, MONTH, WEEKDAY = FIELD_SPECS


class TestMacros(unittest.TestCase):
    def test_daily(self) -> None:
        entry = parse_crontab_line("@daily /usr/local/bin/backup --full")
        self.assertEqual(
            entry,
            CrontabEntry(
                "@daily",
                "/usr/local/bin/backup --full",
                "@daily",
                ((0,), (0,), tuple(range(1, 32)), tuple(range(1, 13)), tuple(range(7))),
            ),
        )

    def test_hourly(self) -> None:
        entry = parse_crontab_line("@hourly run")
        assert entry is not None
        self.assertEqual(entry.fields[0], (0,))
        self.assertEqual(entry.fields[1], tuple(range(24)))

    def test_every_macro_expands_to_its_equivalent(self) -> None:
        for macro, expansion in MACROS.items():
            with self.subTest(macro=macro):
                entry = parse_crontab_line(f"{macro} cmd")
                assert entry is not None
                self.assertEqual(entry.macro, macro)
                if expansion is None:
                    self.assertEqual(entry.fields, ())
                else:
                    self.assertEqual(entry.fields, parse_crontab_line(f"{expansion} cmd").fields)

    def test_macro_is_case_insensitive_and_tab_separated(self) -> None:
        entry = parse_crontab_line("@DAILY\tcmd arg")
        assert entry is not None
        self.assertEqual((entry.macro, entry.schedule, entry.command), ("@daily", "@daily", "cmd arg"))

    def test_unknown_macro(self) -> None:
        with self.assertRaisesRegex(CrontabLineError, "unknown macro '@often'"):
            parse_crontab_line("@often cmd")

    def test_macro_without_command(self) -> None:
        for line in ("@daily", "@hourly   "):
            with self.subTest(line=line):
                with self.assertRaisesRegex(CrontabLineError, "has no command"):
                    parse_crontab_line(line)


class TestFiveFieldSchedules(unittest.TestCase):
    def test_all_stars(self) -> None:
        entry = parse_crontab_line("* * * * * echo hi")
        assert entry is not None
        self.assertIsNone(entry.macro)
        self.assertEqual(entry.schedule, "* * * * *")
        self.assertEqual(entry.command, "echo hi")
        self.assertEqual(len(entry.fields[0]), 60)

    def test_lists_ranges_steps_and_names(self) -> None:
        entry = parse_crontab_line("*/15 9-17/4 1,15 jan-mar MON-fri /usr/bin/poll --quiet")
        assert entry is not None
        self.assertEqual(
            entry.fields,
            ((0, 15, 30, 45), (9, 13, 17), (1, 15), (1, 2, 3), (1, 2, 3, 4, 5)),
        )
        self.assertEqual(entry.command, "/usr/bin/poll --quiet")

    def test_schedule_whitespace_is_normalized_and_command_kept(self) -> None:
        entry = parse_crontab_line("  0\t12   *  *  *   echo  'a  b'  ")
        assert entry is not None
        self.assertEqual(entry.schedule, "0 12 * * *")
        self.assertEqual(entry.command, "echo  'a  b'")

    def test_bounds_are_inclusive(self) -> None:
        entry = parse_crontab_line("59 23 31 12 7 cmd")
        assert entry is not None
        self.assertEqual(entry.fields, ((59,), (23,), (31,), (12,), (0,)))
        entry = parse_crontab_line("0 0 1 1 0 cmd")
        assert entry is not None
        self.assertEqual(entry.fields, ((0,), (0,), (1,), (1,), (0,)))

    def test_too_few_fields(self) -> None:
        for line in ("* * * * *", "* * * cmd", "0"):
            with self.subTest(line=line):
                with self.assertRaisesRegex(CrontabLineError, "expected 5 schedule fields"):
                    parse_crontab_line(line)

    def test_out_of_range_fields(self) -> None:
        cases = {
            "60 * * * * cmd": "minute: 60 is out of range 0-59",
            "* 24 * * * cmd": "hour: 24 is out of range 0-23",
            "* * 0 * * cmd": "day of month: 0 is out of range 1-31",
            "* * 32 * * cmd": "day of month: 32 is out of range 1-31",
            "* * * 0 * cmd": "month: 0 is out of range 1-12",
            "* * * 13 * cmd": "month: 13 is out of range 1-12",
            "* * * * 8 cmd": "day of week: 8 is out of range 0-7",
            "0-60 * * * * cmd": "minute: 60 is out of range 0-59",
            "1,2,99 * * * * cmd": "minute: 99 is out of range 0-59",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(CrontabLineError) as caught:
                    parse_crontab_line(line)
                self.assertEqual(str(caught.exception), message)


class TestParseField(unittest.TestCase):
    def test_single_value_and_list_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(parse_field("30,5,5,10", MINUTE), (5, 10, 30))

    def test_value_with_step_runs_to_maximum(self) -> None:
        self.assertEqual(parse_field("50/5", MINUTE), (50, 55))

    def test_star_with_step(self) -> None:
        self.assertEqual(parse_field("*/6", HOUR), (0, 6, 12, 18))
        self.assertEqual(parse_field("*/5", DAY), (1, 6, 11, 16, 21, 26, 31))

    def test_step_larger_than_range(self) -> None:
        self.assertEqual(parse_field("*/100", MINUTE), (0,))

    def test_single_value_range(self) -> None:
        self.assertEqual(parse_field("5-5", HOUR), (5,))

    def test_names_are_case_insensitive(self) -> None:
        self.assertEqual(parse_field("Dec,JAN", MONTH), (1, 12))
        self.assertEqual(parse_field("sun,SAT", WEEKDAY), (0, 6))

    def test_weekday_seven_folds_into_sunday(self) -> None:
        self.assertEqual(parse_field("5-7", WEEKDAY), (0, 5, 6))
        self.assertEqual(parse_field("0,7", WEEKDAY), (0,))

    def test_names_only_valid_in_their_field(self) -> None:
        with self.assertRaisesRegex(CrontabLineError, "minute: 'jan' is not a number"):
            parse_field("jan", MINUTE)
        with self.assertRaisesRegex(CrontabLineError, "month: 'mon' is not a number"):
            parse_field("mon", MONTH)

    def test_malformed_values(self) -> None:
        for text in ("-1", "1.5", "a", "**", "1-", "-", "+5", "٥", "1-2-3"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(CrontabLineError, "is not a number"):
                    parse_field(text, MINUTE)

    def test_bad_steps(self) -> None:
        cases = {
            "*/0": "step must be at least 1",
            "*/": "step '' is not a number",
            "*/x": "step 'x' is not a number",
            "1-5/2/3": "step '2/3' is not a number",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(CrontabLineError, message):
                    parse_field(text, MINUTE)

    def test_backwards_range(self) -> None:
        with self.assertRaisesRegex(CrontabLineError, "hour: range '17-9' runs backwards"):
            parse_field("17-9", HOUR)

    def test_empty_field_and_items(self) -> None:
        with self.assertRaisesRegex(CrontabLineError, "field is empty"):
            parse_field("", MINUTE)
        for text in ("1,", ",1", "1,,2"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(CrontabLineError, "empty list item"):
                    parse_field(text, MINUTE)


class TestNonEntries(unittest.TestCase):
    def test_blank_and_comment_lines(self) -> None:
        for line in ("", "   ", "\t", "# nightly jobs", "   #* * * * * cmd"):
            with self.subTest(line=line):
                self.assertIsNone(parse_crontab_line(line))
                self.assertIsNone(validate_crontab_line(line))

    def test_trailing_newline_is_ignored(self) -> None:
        entry = parse_crontab_line("@daily cmd\n")
        assert entry is not None
        self.assertEqual(entry.command, "cmd")

    def test_embedded_line_break_rejected(self) -> None:
        with self.assertRaisesRegex(CrontabLineError, "line breaks"):
            parse_crontab_line("@daily a\n@hourly b")

    def test_non_string_rejected(self) -> None:
        for value in (None, 5, b"@daily cmd", ["@daily", "cmd"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_crontab_line(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    validate_crontab_line(value)  # type: ignore[arg-type]


class TestValidateCrontabLine(unittest.TestCase):
    def test_valid_lines(self) -> None:
        for line in ("@daily cmd", "@hourly cmd", "*/5 * * * * cmd", "0 0 1 1 sun cmd"):
            with self.subTest(line=line):
                self.assertIsNone(validate_crontab_line(line))

    def test_invalid_lines_return_message(self) -> None:
        self.assertEqual(validate_crontab_line("* 25 * * * cmd"), "hour: 25 is out of range 0-23")
        self.assertEqual(validate_crontab_line("@weekly"), "@weekly entry has no command")

    def test_deterministic(self) -> None:
        line = "*/7 1,3-5 * jan,jul 1-5 cmd"
        self.assertEqual(parse_crontab_line(line), parse_crontab_line(line))
        self.assertEqual(validate_crontab_line("60 * * * * x"), validate_crontab_line("60 * * * * x"))


if __name__ == "__main__":
    unittest.main()
