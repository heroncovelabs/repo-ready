import unittest

from repo_ready.crontab_line_validator_a23p1_d23m2_122 import (
    CrontabValidationError,
    is_valid_crontab_line,
    parse_crontab_line,
)


class TestCrontab(unittest.TestCase):
    def test_macros(self) -> None:
        e = parse_crontab_line("@daily /bin/run --x")
        self.assertTrue(e.is_macro)
        self.assertEqual(e.schedule, "@daily")
        self.assertEqual(e.command, "/bin/run --x")
        self.assertTrue(is_valid_crontab_line("@hourly echo hi"))

    def test_five_fields(self) -> None:
        e = parse_crontab_line("*/15 0-6 1,15 jan-mar mon-fri  echo  hi")
        self.assertFalse(e.is_macro)
        self.assertEqual(e.fields, ("*/15", "0-6", "1,15", "jan-mar", "mon-fri"))
        self.assertEqual(e.command, "echo  hi")
        self.assertTrue(is_valid_crontab_line("59 23 31 12 7 x"))
        self.assertTrue(is_valid_crontab_line("0 0 * * 0 x"))

    def test_out_of_range(self) -> None:
        for line in (
            "60 * * * * x",
            "* 24 * * * x",
            "* * 0 * * x",
            "* * 32 * * x",
            "* * * 0 * x",
            "* * * 13 * x",
            "* * * * 8 x",
            "*/0 * * * * x",
            "*/60 * * * * x",
            "5-60 * * * * x",
        ):
            with self.subTest(line=line):
                self.assertFalse(is_valid_crontab_line(line))

    def test_malformed(self) -> None:
        for line in (
            "",
            "   ",
            "@never x",
            "@daily",
            "@daily   ",
            "* * * * *",
            "* * * * x",
            "5-1 * * * * x",
            "1-2-3 * * * * x",
            ", * * * * x",
            "1,,2 * * * * x",
            "1, * * * * x",
            "a * * * * x",
            "-1 * * * * x",
            "* * * foo * x",
            "*/ * * * * x",
            "*/a * * * * x",
            "* * * * * x\ny",
        ):
            with self.subTest(line=line):
                with self.assertRaises(CrontabValidationError):
                    parse_crontab_line(line)

    def test_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_crontab_line(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
