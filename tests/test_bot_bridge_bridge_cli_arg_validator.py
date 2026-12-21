import unittest
from dataclasses import FrozenInstanceError

from repo_ready import bot_bridge_bridge_cli_arg_validator as validator
from repo_ready.bot_bridge_bridge_cli_arg_validator import (
    BOT_BRIDGE_COMMANDS,
    CODES,
    SIGNATURE,
    ArgDiagnostic,
    ArgValidationReport,
    CommandSpec,
    OptionSpec,
    format_diagnostics,
    validate_cli_args,
)

JOB_ID = "job_0123456789ab"
SUBMIT = ["submit", "--repo", "acme/widgets", "--visibility", "public"]


def codes(report: ArgValidationReport) -> list[str]:
    return [diagnostic.code for diagnostic in report.diagnostics]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in validator.__all__:
            self.assertTrue(hasattr(validator, name), name)

    def test_default_commands(self) -> None:
        self.assertEqual(sorted(BOT_BRIDGE_COMMANDS), ["cancel", "status", "submit"])

    def test_records_are_frozen(self) -> None:
        report = validate_cli_args(SUBMIT)
        with self.assertRaises(FrozenInstanceError):
            report.command = "status"  # type: ignore[misc]


class TestValidCommandLines(unittest.TestCase):
    def test_minimal_submit(self) -> None:
        report = validate_cli_args(SUBMIT)
        self.assertTrue(report.ok)
        self.assertEqual(report.command, "submit")
        self.assertEqual(
            dict(report.values),
            {"repo": "acme/widgets", "visibility": "public", "graded": False, "dry-run": False},
        )

    def test_full_submit_with_inline_values(self) -> None:
        report = validate_cli_args(
            [
                "submit",
                "--repo=acme/widgets",
                "--visibility=private",
                "--branch",
                "feature/login",
                "--graded",
                "--timeout-minutes=30",
                "--dry-run",
            ]
        )
        self.assertTrue(report.ok, report.diagnostics)
        self.assertEqual(report.values["visibility"], "private")
        self.assertEqual(report.values["branch"], "feature/login")
        self.assertIs(report.values["graded"], True)
        self.assertEqual(report.values["timeout-minutes"], 30)
        self.assertIs(report.values["dry-run"], True)

    def test_status_and_cancel(self) -> None:
        status = validate_cli_args(["status", "--job", JOB_ID, "--json"])
        self.assertTrue(status.ok)
        self.assertEqual(dict(status.values), {"job": JOB_ID, "json": True})
        cancel = validate_cli_args(["cancel", f"--job={JOB_ID}", "--reason", "wrong branch"])
        self.assertTrue(cancel.ok)
        self.assertEqual(cancel.values["reason"], "wrong branch")

    def test_accepts_tuple_argv(self) -> None:
        self.assertTrue(validate_cli_args(tuple(SUBMIT)).ok)


class TestCommandDiagnostics(unittest.TestCase):
    def test_missing_command(self) -> None:
        report = validate_cli_args([])
        self.assertEqual(codes(report), ["missing_command"])
        self.assertIn("cancel, status, submit", report.diagnostics[0].hint)

    def test_unknown_command_suggests_closest(self) -> None:
        report = validate_cli_args(["sumbit", "--repo", "acme/widgets"])
        self.assertEqual(codes(report), ["unknown_command"])
        self.assertIn("did you mean 'submit'?", report.diagnostics[0].hint)

    def test_unknown_command_without_suggestion(self) -> None:
        report = validate_cli_args(["deploy"])
        self.assertNotIn("did you mean", report.diagnostics[0].hint)
        self.assertIn("use one of", report.diagnostics[0].hint)


class TestOptionDiagnostics(unittest.TestCase):
    def test_missing_required(self) -> None:
        report = validate_cli_args(["submit"])
        self.assertEqual(codes(report), ["missing_required", "missing_required"])
        self.assertEqual([d.option for d in report.diagnostics], ["repo", "visibility"])
        self.assertEqual(report.diagnostics[1].hint, "add --visibility public|private")

    def test_unknown_option_suggests_and_skips_value(self) -> None:
        report = validate_cli_args(SUBMIT + ["--brnch", "main"])
        self.assertEqual(codes(report), ["unknown_option"])
        self.assertIn("did you mean '--branch'?", report.diagnostics[0].hint)

    def test_unexpected_positional(self) -> None:
        report = validate_cli_args(SUBMIT + ["extra"])
        self.assertEqual(codes(report), ["unexpected_positional"])
        self.assertEqual(report.diagnostics[0].option, "")

    def test_double_dash_is_positional(self) -> None:
        self.assertEqual(codes(validate_cli_args(SUBMIT + ["--"])), ["unexpected_positional"])

    def test_duplicate_option(self) -> None:
        report = validate_cli_args(SUBMIT + ["--repo", "acme/other", "--graded", "--graded"])
        self.assertEqual(codes(report), ["duplicate_option", "duplicate_option"])
        self.assertEqual(report.values["repo"], "acme/widgets")
        self.assertIs(report.values["graded"], True)

    def test_missing_value_at_end_and_before_option(self) -> None:
        report = validate_cli_args(["submit", "--repo", "--visibility"])
        self.assertEqual(codes(report), ["missing_value", "missing_value"])
        self.assertEqual(report.diagnostics[0].hint, "pass --repo OWNER/NAME")

    def test_flag_with_value(self) -> None:
        report = validate_cli_args(SUBMIT + ["--dry-run=yes"])
        self.assertEqual(codes(report), ["flag_with_value"])
        self.assertIs(report.values["dry-run"], False)


class TestValueDiagnostics(unittest.TestCase):
    def test_choice_with_suggestion(self) -> None:
        report = validate_cli_args(["submit", "--repo", "acme/widgets", "--visibility", "privte"])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertEqual(
            report.diagnostics[0].hint, "did you mean 'private'? use one of: public, private"
        )

    def test_bad_repo_form(self) -> None:
        report = validate_cli_args(["submit", "--repo", "widgets", "--visibility", "public"])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertIn("not in the expected form", report.diagnostics[0].message)
        self.assertIn("OWNER/NAME", report.diagnostics[0].hint)

    def test_empty_value(self) -> None:
        report = validate_cli_args(["status", "--job="])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertEqual(report.diagnostics[0].message, "--job is empty")

    def test_integer_not_a_number(self) -> None:
        report = validate_cli_args(SUBMIT + ["--timeout-minutes", "ten"])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertIn("not a whole number", report.diagnostics[0].message)

    def test_integer_below_minimum(self) -> None:
        report = validate_cli_args(SUBMIT + ["--timeout-minutes", "-5"])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertEqual(report.diagnostics[0].message, "--timeout-minutes is -5, below the minimum 1")

    def test_bad_job_id(self) -> None:
        report = validate_cli_args(["cancel", "--job", "JOB_XYZ"])
        self.assertEqual(codes(report), ["invalid_value"])
        self.assertNotIn("job", report.values)

    def test_long_values_are_truncated(self) -> None:
        secret = "hunter2" * 10
        report = validate_cli_args(["status", "--job", secret])
        message = report.diagnostics[0].message
        self.assertNotIn(secret, message)
        self.assertIn("'hunter2hunte...'", message)


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_diagnostics_sorted_by_code_order(self) -> None:
        report = validate_cli_args(["submit", "stray", "--visibility", "open", "--nope"])
        found = codes(report)
        self.assertEqual(found, sorted(found, key=CODES.index))
        self.assertEqual(found, ["unexpected_positional", "unknown_option", "invalid_value", "missing_required"])

    def test_repeatable(self) -> None:
        argv = ["submit", "--visibility", "x", "--branch", "", "--foo"]
        self.assertEqual(validate_cli_args(argv), validate_cli_args(argv))


class TestCustomSpecs(unittest.TestCase):
    def test_custom_command_table(self) -> None:
        commands = {"ping": CommandSpec("ping", (OptionSpec("count", kind="integer"),))}
        self.assertEqual(validate_cli_args(["ping", "--count", "3"], commands).values, {"count": 3})
        self.assertEqual(codes(validate_cli_args(["status"], commands)), ["unknown_command"])

    def test_invalid_option_specs(self) -> None:
        bad = [
            {"name": "Bad"},
            {"name": "x", "kind": "list"},
            {"name": "x", "kind": "choice"},
            {"name": "x", "choices": ("a",)},
            {"name": "x", "kind": "flag", "required": True},
            {"name": "x", "kind": "integer", "pattern": "[0-9]+"},
            {"name": "x", "minimum": 1},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OptionSpec(**kwargs)  # type: ignore[arg-type]

    def test_invalid_command_specs(self) -> None:
        with self.assertRaises(ValueError):
            CommandSpec("Run", ())
        with self.assertRaises(ValueError):
            CommandSpec("run", (OptionSpec("a"), OptionSpec("a")))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            validate_cli_args("submit --repo acme/widgets")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_cli_args(["submit", 3])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_cli_args(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_cli_args(["submit"], [])  # type: ignore[arg-type]


class TestFormatDiagnostics(unittest.TestCase):
    def test_ok_report(self) -> None:
        text = format_diagnostics(validate_cli_args(SUBMIT))
        self.assertEqual(text, f"submit: arguments OK\n-- {SIGNATURE}\n")

    def test_problem_report(self) -> None:
        text = format_diagnostics(validate_cli_args(["status"]))
        self.assertEqual(
            text,
            "status: 1 argument problem\n"
            "- [missing_required] status requires --job\n"
            "  fix: add --job job_ plus 12 hex\n"
            "-- The Ormas team\n",
        )

    def test_missing_command_label(self) -> None:
        report = ArgValidationReport("", {}, (ArgDiagnostic("missing_command", "", "a", "b"),))
        self.assertTrue(format_diagnostics(report).startswith("bot bridge: 1 argument problem"))


if __name__ == "__main__":
    unittest.main()
