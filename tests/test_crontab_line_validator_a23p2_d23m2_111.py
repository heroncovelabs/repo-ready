import unittest

from repo_ready.crontab_line_validator_a23p2_d23m2_111 import (
    CrontabEntry,
    CrontabError,
    is_valid_crontab_line,
    validate_crontab_line,
)


class TestValid(unittest.TestCase):
    def test_macros(self) -> None:
        e = validate_crontab_line("@daily /bin/run --x")
        self.assertEqual(e, CrontabEntry("@daily", "/bin/run --x", "@daily"))
        self.assertEqual(validate_crontab_line("@HOURLY job").macro, "@hourly")

    def test_five_fields(self) -> None:
        e = validate_crontab_line("*/15 0-6 1,15 jan-mar mon-fri  echo hi")
        self.assertEqual(e.schedule, "*/15 0-6 1,15 jan-mar mon-fri")
        self.assertEqual(e.command, "echo hi")
        self.assertIsNone(e.macro)

    def test_boundaries(self) -> None:
        self.assertTrue(is_valid_crontab_line("0 0 1 1 0 x"))
        self.assertTrue(is_valid_crontab_line("59 23 31 12 7 x"))
        self.assertTrue(is_valid_crontab_line("1-5/2 * * * * x"))


class TestInvalid(unittest.TestCase):
    def test_out_of_range(self) -> None:
        for line in (
            "60 * * * * x",
            "* 24 * * * x",
            "* * 0 * * x",
            "* * 32 * * x",
            "* * * 0 * x",
            "* * * 13 * x",
            "* * * * 8 x",
            "1-60 * * * * x",
        ):
            with self.subTest(line=line):
                with self.assertRaises(CrontabError):
                    validate_crontab_line(line)

    def test_malformed(self) -> None:
        for line in (
            "",
            "   ",
            "# * * * * * x",
            "@daily",
            "@never x",
            "* * * * *",
            "* * * * x",
            "*/0 * * * * x",
            "*/ * * * * x",
            "5-1 * * * * x",
            "1,,2 * * * * x",
            ", * * * * x",
            "a * * * * x",
            "- * * * * x",
            "* * * foo * x",
            "* * * * * x\ny",
            "-1 * * * * x",
        ):
            with self.subTest(line=line):
                with self.assertRaises(CrontabError):
                    validate_crontab_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(CrontabError):
            validate_crontab_line(None)  # type: ignore[arg-type]
        self.assertFalse(is_valid_crontab_line("bad"))


if __name__ == "__main__":
    unittest.main()
