import unittest
from dataclasses import FrozenInstanceError

from repo_ready.crontab_line_validator_n23p1 import (
    CrontabEntry,
    validate_crontab_line,
)


class TestValidEntries(unittest.TestCase):
    def test_five_field_entry(self) -> None:
        self.assertEqual(
            validate_crontab_line("5 4 3 2 1 /bin/backup --all"),
            CrontabEntry("5", "4", "3", "2", "1", "/bin/backup --all"),
        )

    def test_macros(self) -> None:
        self.assertEqual(
            validate_crontab_line("@daily run"),
            CrontabEntry("0", "0", "*", "*", "*", "run", "@daily"),
        )
        self.assertEqual(
            validate_crontab_line("@hourly run now"),
            CrontabEntry("0", "*", "*", "*", "*", "run now", "@hourly"),
        )

    def test_field_boundaries(self) -> None:
        for schedule in ("0 0 1 1 0", "59 23 31 12 7", "00 007 01 01 0"):
            with self.subTest(schedule=schedule):
                entry = validate_crontab_line(f"{schedule} cmd")
                self.assertEqual(entry.minute, schedule.split()[0])

    def test_lists_ranges_steps_and_names(self) -> None:
        for schedule in (
            "*/15 * * * *",
            "0,30 9-17 * * 1-5",
            "0-59/59 0-23/2 1-31/31 */12 */7",
            "5-5 * * * *",
            "0 0 * JAN,dec Sun",
            "0 0 * jan-Mar mon-fri",
            "1,2-4,*/5 * * * *",
        ):
            with self.subTest(schedule=schedule):
                entry = validate_crontab_line(f"{schedule} cmd")
                self.assertIsNone(entry.macro)
                self.assertEqual(entry.command, "cmd")

    def test_whitespace_and_command_preserved(self) -> None:
        entry = validate_crontab_line(" \t0\t1  * * *   echo  'a  b' # x %y ")
        self.assertEqual(entry.minute, "0")
        self.assertEqual(entry.hour, "1")
        self.assertEqual(entry.command, "echo  'a  b' # x %y ")

    def test_trailing_line_ending_ignored(self) -> None:
        for ending in ("\n", "\r\n"):
            with self.subTest(ending=ending):
                self.assertEqual(
                    validate_crontab_line(f"@daily run{ending}").command, "run"
                )

    def test_to_dict(self) -> None:
        self.assertEqual(
            validate_crontab_line("@hourly run").to_dict(),
            {
                "minute": "0",
                "hour": "*",
                "day_of_month": "*",
                "month": "*",
                "day_of_week": "*",
                "command": "run",
                "macro": "@hourly",
            },
        )

    def test_entry_is_immutable_and_deterministic(self) -> None:
        entry = validate_crontab_line("@daily run")
        self.assertEqual(entry, validate_crontab_line("@daily run"))
        with self.assertRaises(FrozenInstanceError):
            entry.command = "other"  # type: ignore[misc]


class TestInvalidEntries(unittest.TestCase):
    def assert_invalid(self, line: str, message: str) -> None:
        with self.subTest(line=line[:60]):
            with self.assertRaisesRegex(ValueError, message):
                validate_crontab_line(line)

    def test_non_string(self) -> None:
        for value in (None, 5, b"@daily run", ["@daily run"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_crontab_line(value)  # type: ignore[arg-type]

    def test_out_of_range_fields(self) -> None:
        cases = (
            ("60 * * * *", "minute"),
            ("* 24 * * *", "hour"),
            ("* * 0 * *", "day-of-month"),
            ("* * 32 * *", "day-of-month"),
            ("* * * 0 *", "month"),
            ("* * * 13 *", "month"),
            ("* * * * 8", "day-of-week"),
            ("1,60 * * * *", "minute"),
            ("* 1-24 * * *", "hour"),
        )
        for schedule, field in cases:
            self.assert_invalid(f"{schedule} cmd", f"{field} value")

    def test_huge_numbers(self) -> None:
        huge = "9" * 5000
        self.assert_invalid(f"{huge} * * * * cmd", "minute value")
        self.assert_invalid(f"*/{huge} * * * * cmd", "minute step")

    def test_malformed_values(self) -> None:
        for minute in ("-1", "1-", "*-5", "1-2-3", "1,,2", "1,", "a", "1.5", "\u0661"):
            self.assert_invalid(f"{minute} * * * * cmd", "minute value")
        self.assert_invalid("jan * * * * cmd", "minute value")
        self.assert_invalid("* * * mon * cmd", "month value")
        self.assert_invalid("* * * * jan cmd", "day-of-week value")

    def test_reversed_ranges(self) -> None:
        self.assert_invalid("5-1 * * * * cmd", "minute range is reversed")
        self.assert_invalid("* * * * fri-mon cmd", "day-of-week range is reversed")

    def test_bad_steps(self) -> None:
        for minute in ("*/0", "*/60", "*/", "*/a", "*/1/2", "1-5/-1"):
            self.assert_invalid(f"{minute} * * * * cmd", "minute step must be")
        self.assert_invalid("5/10 * * * * cmd", "step needs")

    def test_blank_and_comment(self) -> None:
        for line in ("", "   ", "\t\n"):
            self.assert_invalid(line, "blank")
        self.assert_invalid("  # 0 0 * * * cmd", "comment")

    def test_multiple_lines(self) -> None:
        for line in ("@daily a\n@daily b", "@daily a\rb", "@daily a\n\n"):
            self.assert_invalid(line, "single entry")

    def test_unsupported_macros(self) -> None:
        for macro in ("@weekly", "@reboot", "@DAILY", "@"):
            self.assert_invalid(f"{macro} cmd", "unsupported macro")

    def test_too_few_fields(self) -> None:
        self.assert_invalid("* * * *", "five fields")
        self.assert_invalid("MAILTO=admin", "five fields")

    def test_missing_command(self) -> None:
        for line in ("* * * * *", "* * * * *   ", "@daily", "@hourly \t"):
            self.assert_invalid(line, "no command")


if __name__ == "__main__":
    unittest.main()
