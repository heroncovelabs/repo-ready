import textwrap
import unittest

from repo_ready.env_contract_checker_d25o4_042 import (
    MASK,
    EnvDiagnostic,
    EnvSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    PORT=8080  # type: int
    DEBUG="false"  # type: bool
    export SITE_URL='https://example.com/#home'  # type: url
    SIGNING=change-me  # type: secret
    DB_PASSWORD=  # optional
    GREETING="say \\"hi\\" # not a comment"
    COLOR=blue#green
    """
)

VALID_ENV = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SITE_URL": "http://localhost:8000",
    "SIGNING": "hunter2",
    "GREETING": "hello",
    "COLOR": "red",
}


def check(env):
    return check_env_contract(parse_env_example(EXAMPLE), env)


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "SITE_URL", "SIGNING", "DB_PASSWORD", "GREETING", "COLOR"],
        )
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "8080", "int", True, 2))
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SIGNING"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].example, "")
        self.assertFalse(specs["DB_PASSWORD"].required)
        self.assertIsNone(specs["DB_PASSWORD"].type)
        self.assertEqual(specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(specs["COLOR"].example, "blue#green")

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("SIGNING=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))

    def test_empty_text_has_no_specs(self) -> None:
        self.assertEqual(parse_env_example("\n# only a comment\n   \n"), [])

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOT AN ASSIGNMENT\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1  # type: float\n": "line 1: unknown type 'float'",
            'A="open\n': "line 1: unterminated quoted value",
            "A='x' trailing\n": "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class CheckTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check(VALID_ENV), [])
        self.assertEqual(format_diagnostics(check(VALID_ENV)), "ok")

    def test_optional_key_may_be_set(self) -> None:
        self.assertEqual(check({**VALID_ENV, "DB_PASSWORD": "hunter2"}), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["SIGNING"]
        self.assertEqual(
            check(env),
            [
                EnvDiagnostic("missing", "PORT", "required key is not set"),
                EnvDiagnostic("missing", "SIGNING", "required key is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = {**VALID_ENV, "ZZZ": "1", "AAA": "2"}
        self.assertEqual(
            [(d.code, d.key) for d in check(env)],
            [("extra", "AAA"), ("extra", "ZZZ")],
        )

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "80a",
            "DEBUG": "maybe",
            "SITE_URL": "not-a-url",
        }
        self.assertEqual(
            check(env),
            [
                EnvDiagnostic("type_mismatch", "DEBUG", "expected bool, got 'maybe'"),
                EnvDiagnostic("type_mismatch", "PORT", "expected int, got '80a'"),
                EnvDiagnostic(
                    "type_mismatch", "SITE_URL", "expected url, got 'not-a-url'"
                ),
            ],
        )

    def test_type_rules(self) -> None:
        cases = [
            ("A=  # type: int", "-42", True),
            ("A=  # type: int", "4.2", False),
            ("A=  # type: int", "", False),
            ("A=  # type: bool", "Off", True),
            ("A=  # type: bool", "2", False),
            ("A=  # type: url", "postgres://db:5432/app", True),
            ("A=  # type: url", "/relative/path", False),
            ("A=  # type: url", "http://[::1", False),
            ("A=  # type: secret", "x", True),
            ("A=  # type: secret", "", False),
        ]
        for line, value, ok in cases:
            with self.subTest(line=line, value=value):
                diagnostics = check_env_contract(parse_env_example(line), {"A": value})
                self.assertEqual(diagnostics == [], ok)

    def test_untyped_keys_accept_any_value(self) -> None:
        specs = parse_env_example("NAME=default\n")
        self.assertEqual(check_env_contract(specs, {"NAME": ""}), [])

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DEBUG": "yes"}
        first = check(env)
        self.assertEqual(first, check(dict(reversed(list(env.items())))))
        self.assertEqual(
            [(d.code, d.key) for d in first],
            [
                ("missing", "COLOR"),
                ("extra", "EXTRA"),
                ("missing", "GREETING"),
                ("type_mismatch", "PORT"),
                ("missing", "SIGNING"),
                ("missing", "SITE_URL"),
            ],
        )

    def test_format_diagnostics(self) -> None:
        env = {**VALID_ENV, "PORT": "x", "NEW": "1"}
        self.assertEqual(
            format_diagnostics(check(env)),
            "extra: NEW: key is not documented in .env.example\n"
            "type_mismatch: PORT: expected int, got 'x'",
        )


class MaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING=  # type: secret\n")
        self.assertEqual(
            check_env_contract(specs, {"SIGNING": ""}),
            [EnvDiagnostic("type_mismatch", "SIGNING", f"expected secret, got {MASK}")],
        )

    def test_secret_values_absent_from_full_report(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        env = {**VALID_ENV, "SIGNING": raw, "PORT": "x", "NEW": "1"}
        diagnostics = check(env)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, format_diagnostics(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_sensitive_named_values_are_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(
            "DB_PASSWORD=  # type: int\n"
            "API_KEY=  # type: url\n"
            "AUTH_TOKEN=  # type: bool\n"
        )
        env = {"DB_PASSWORD": raw, "API_KEY": raw, "AUTH_TOKEN": raw, "MY_SECRET": raw}
        diagnostics = check_env_contract(specs, env)
        self.assertEqual(len(diagnostics), 4)
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw, report)
        for diagnostic in diagnostics:
            self.assertNotIn(raw, repr(diagnostic))
        self.assertEqual(report.count(MASK), 3)

    def test_extra_keys_never_show_values(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract([], {"PLAIN": raw})
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_sensitive_name_detection(self) -> None:
        sensitive = ["PASSWORD", "db_password", "API_KEY", "GITHUB_TOKEN", "AWS_SECRET", "PRIVATE_PEM"]
        for name in sensitive:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DEBUG", "KEYBOARD_LAYOUT", "PASSPORT_OFFICE"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
