import dataclasses
import unittest

from repo_ready.crontab_line_validator_a23p2 import (
    CrontabLineResult,
    validate_crontab_line,
)

LABELS = ("minute", "hour", "day-of-month", "month", "day-of-week")


def with_field(index: int, token: str) -> str:
    fields = ["*"] * 5
    fields[index] = token
    return " ".join(fields) + " run"


class TestMacros(unittest.TestCase):
    def test_supported_macros(self) -> None:
        for macro in ("@daily", "@hourly"):
            with self.subTest(macro=macro):
                result = validate_crontab_line(f"{macro} /bin/job --all")
                self.assertEqual(
                    result, CrontabLineResult((macro,), "/bin/job --all", ())
                )
                self.assertTrue(result.ok)

    def test_unsupported_macros(self) -> None:
        for macro in ("@weekly", "@reboot", "@DAILY", "@dailyx", "@"):
            with self.subTest(macro=macro):
                result = validate_crontab_line(f"{macro} run")
                self.assertEqual(result.errors, (f"unsupported macro: {macro!r}",))

    def test_macro_without_command(self) -> None:
        for line in ("@daily", "@hourly   \t"):
            with self.subTest(line=line):
                self.assertEqual(validate_crontab_line(line).errors, ("missing command",))


class TestSchedules(unittest.TestCase):
    def test_splits_schedule_and_keeps_command_verbatim(self) -> None:
        result = validate_crontab_line("  5\t4  * *   sun echo  'a  b' # c % d\r\n")
        self.assertTrue(result.ok)
        self.assertEqual(result.schedule, ("5", "4", "*", "*", "sun"))
        self.assertEqual(result.command, "echo  'a  b' # c % d")

    def test_field_boundaries(self) -> None:
        bounds = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
        for index, (low, high) in enumerate(bounds):
            for value in (low, high):
                with self.subTest(field=LABELS[index], value=value):
                    self.assertTrue(validate_crontab_line(with_field(index, str(value))).ok)
            outside = [high + 1] + ([low - 1] if low else [])
            for value in outside:
                with self.subTest(field=LABELS[index], value=value):
                    result = validate_crontab_line(with_field(index, str(value)))
                    self.assertEqual(
                        result.errors,
                        (f"invalid {LABELS[index]} field: '{value}'",),
                    )

    def test_valid_syntax(self) -> None:
        cases = (
            (0, "*/15"),
            (0, "0,15,30,45"),
            (0, "10-20/2"),
            (0, "1-5,*/20,59"),
            (0, "007"),
            (0, "5-5"),
            (1, "*/23"),
            (3, "JAN"),
            (3, "jan-Mar,dec"),
            (4, "mon-fri"),
            (4, "mon-sun"),
            (4, "sat,SUN"),
        )
        for index, token in cases:
            with self.subTest(field=LABELS[index], token=token):
                self.assertEqual(validate_crontab_line(with_field(index, token)).errors, ())

    def test_invalid_syntax_and_ranges(self) -> None:
        cases = (
            (0, "-1"),
            (0, "1-60"),
            (0, "0,60"),
            (0, "20-10"),
            (0, "*/0"),
            (0, "*/60"),
            (0, "5/10"),
            (0, "1,,2"),
            (0, "1,"),
            (0, "1-"),
            (0, "1-2-3"),
            (0, "**"),
            (0, "?"),
            (0, "mon"),
            (0, "\u0665"),
            (0, "9" * 5000),
            (0, "*/" + "9" * 5000),
            (2, "L"),
            (3, "january"),
            (3, "mon"),
            (4, "jan"),
            (4, "fri-mon"),
        )
        for index, token in cases:
            with self.subTest(field=LABELS[index], token=token[:20]):
                self.assertEqual(
                    validate_crontab_line(with_field(index, token)).errors,
                    (f"invalid {LABELS[index]} field: {token!r}",),
                )

    def test_reports_every_bad_field_in_order(self) -> None:
        result = validate_crontab_line("60 24 0 13 8")
        self.assertEqual(
            result.errors,
            (
                "invalid minute field: '60'",
                "invalid hour field: '24'",
                "invalid day-of-month field: '0'",
                "invalid month field: '13'",
                "invalid day-of-week field: '8'",
                "missing command",
            ),
        )
        self.assertFalse(result.ok)


class TestMalformedLines(unittest.TestCase):
    def test_non_entries(self) -> None:
        for line in ("", " \t\n", "# * * * * * run", "   # note"):
            with self.subTest(line=line):
                self.assertEqual(
                    validate_crontab_line(line),
                    CrontabLineResult(
                        (), "", ("blank line or comment is not a crontab entry",)
                    ),
                )

    def test_too_few_fields(self) -> None:
        for line in ("*", "* * * *", "MAILTO=ops@example.com"):
            with self.subTest(line=line):
                self.assertEqual(
                    validate_crontab_line(line).errors,
                    ("expected 5 schedule fields followed by a command",),
                )

    def test_embedded_line_breaks_and_nul(self) -> None:
        for line in ("@daily a\n@daily b", "@daily a\rb", "@daily a\0b"):
            with self.subTest(line=line):
                self.assertEqual(
                    validate_crontab_line(line).errors,
                    ("entry must be a single line without NUL characters",),
                )

    def test_result_is_frozen(self) -> None:
        result = validate_crontab_line("@daily run")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.command = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
