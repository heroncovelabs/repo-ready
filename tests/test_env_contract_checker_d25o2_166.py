import unittest

from repo_ready.env_contract_checker_d25o2_166 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080 # type: int
DEBUG='false'  # type: bool
DATABASE_URL=postgres://localhost/db  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080", 3))
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(specs["SIGNING_KEY"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_value_keeps_hash_and_escapes(self) -> None:
        (spec,) = parse_env_example('GREETING="say \\"hi\\" # not a comment" # type: str\n')
        self.assertEqual(spec.default, 'say "hi" # not a comment')
        (spec,) = parse_env_example("COLOR=#fff\n")
        self.assertEqual(spec.default, "")
        (spec,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(spec.default, "page#top")

    def test_errors_report_line_numbers(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: expected KEY=value"):
            parse_env_example("A=1\nnot an assignment\n")
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("A=1 # type: float\n")
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" y\n')

    def test_spec_repr_hides_default(self) -> None:
        (spec,) = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))
        self.assertTrue(spec.sensitive)


class TestCheck(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.to_text(), "env contract OK")

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["SIGNING_KEY"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            report.diagnostics,
            (
                Diagnostic("missing", "PORT", "required int key is not set"),
                Diagnostic("missing", "SIGNING_KEY", "required secret key is not set"),
            ),
        )

    def test_optional_key_may_be_absent_or_present(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}).ok)

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "UNUSED": "x"})
        self.assertEqual(
            report.diagnostics,
            (Diagnostic("extra", "UNUSED", "undocumented key (value 'x')"),),
        )

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SIGNING_KEY": "",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([d.code for d in report.diagnostics], ["type"] * 4)
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages["PORT"], "expected int, got 'eighty'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["DATABASE_URL"])
        self.assertEqual(messages["SIGNING_KEY"], f"expected non-empty secret, got {MASK}")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number in ("0", "-5", "+12"):
            for flag in ("TRUE", "no", "On", "0"):
                self.assertTrue(check_env_contract(specs, {"N": number, "B": flag}).ok)

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [d.key for d in first.diagnostics]
        self.assertEqual(keys, sorted(keys))
        port = [d.code for d in first.diagnostics if d.key == "PORT"]
        self.assertEqual(port, ["type"])

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8000})


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "client_secret", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DATABASE_URL", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_values_never_appear_in_output(self) -> None:
        raw_secret = "hun" + "ter2-" + "s3cr3t"
        text = (
            "SIGNING_KEY= # type: secret\n"
            "DB_PASSWORD= # type: int\n"
            "SESSION_TOKEN= # type: url\n"
        )
        candidate = {
            "SIGNING_KEY": raw_secret,
            "DB_PASSWORD": raw_secret,
            "SESSION_TOKEN": raw_secret,
            "EXTRA_API_KEY": raw_secret,
        }
        report = check_env_contract(text, candidate)
        output = report.to_text() + repr(report) + "".join(map(str, report.diagnostics))
        self.assertNotIn(raw_secret, output)
        self.assertNotIn("s3cr3t", output)
        flagged = {d.key for d in report.diagnostics}
        self.assertEqual(flagged, {"DB_PASSWORD", "SESSION_TOKEN", "EXTRA_API_KEY"})
        for diagnostic in report.diagnostics:
            self.assertIn(MASK, diagnostic.message)

    def test_non_sensitive_values_are_shown(self) -> None:
        report = check_env_contract("PLAIN= # type: secret\nPLAIN_INT= # type: int\n", {
            "PLAIN": "hunter2",
            "PLAIN_INT": "abc",
        })
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages, {"PLAIN_INT": "expected int, got 'abc'"})

    def test_type_error_message_masks_secret_typed_key(self) -> None:
        report = check_env_contract("CERT= # type: secret\n", {"CERT": ""})
        self.assertEqual(report.diagnostics[0].message, f"expected non-empty secret, got {MASK}")


if __name__ == "__main__":
    unittest.main()
