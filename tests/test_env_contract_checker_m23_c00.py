import unittest

from repo_ready.env_contract_checker_m23_c00 import (
    MASK,
    ContractIssue,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # plain string
PORT=8080 # type: int
DEBUG='false' # type: bool
HOMEPAGE=https://example.com/#top # type: url
API_TOKEN= # type: secret
DB_PASSWORD=
LOG_LEVEL=info # type: str, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "HOMEPAGE": "https://example.org/path",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "API_TOKEN", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["HOMEPAGE"].example, "https://example.com/#top")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["API_TOKEN"].example, "")

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["HOMEPAGE"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_double_quote_escapes_and_hash_inside_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\" # not a comment" # type: str\nB=\'raw\\n\'\n')
        self.assertEqual(specs["A"].example, 'say "hi" # not a comment')
        self.assertEqual(specs["B"].example, "raw\\n")

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_lines_rejected_without_value(self) -> None:
        for text in ("NOT A LINE\n", "1BAD=x\n", 'A="open\n', 'A="x" junk\n', "A=1\nA=2\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2 # type: secret\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            report.issues, (ContractIssue("missing", "PORT", "required key is not set"),)
        )

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID)
        self.assertTrue(check_env_contract(self.specs, VALID).ok)

    def test_extra_undocumented_key_reported_without_value(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "UNDOCUMENTED": "hunter2"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("extra", "UNDOCUMENTED")])
        self.assertNotIn("hunter2", report.format())

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "HOMEPAGE": "not a url",
        }
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [str(issue) for issue in report.issues],
            [
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: HOMEPAGE: expected url, got 'not a url'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_type_validators_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for candidate in (
            {"N": "-42", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(candidate=candidate):
                self.assertTrue(check_env_contract(specs, candidate).ok)
        for url in ("example.com", "http://", "://host", ""):
            with self.subTest(url=url):
                self.assertFalse(check_env_contract(specs, {"N": "1", "B": "1", "U": url}).ok)

    def test_issues_sorted_by_kind_then_key(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2", "PORT": "x", "DEBUG": "x"}
        report = check_env_contract(self.specs, candidate)
        order = [(issue.kind, issue.key) for issue in report.issues]
        self.assertEqual(
            order,
            [
                ("missing", "API_TOKEN"),
                ("missing", "APP_NAME"),
                ("missing", "DB_PASSWORD"),
                ("missing", "HOMEPAGE"),
                ("extra", "ALPHA"),
                ("extra", "ZED"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(report, check_env_contract(self.specs, dict(reversed(candidate.items()))))

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID, "PORT": 8080})


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotated_value_masked(self) -> None:
        specs = parse_env_example("SIGNING=x # type: secret\n")
        report = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(str(report.issues[0]), f"type_mismatch: SIGNING: expected secret, got {MASK}")

    def test_sensitive_named_value_masked_on_type_mismatch(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example(
            "DB_PASSWORD=1 # type: int\nSERVICE_APIKEY=1 # type: int\nCALLBACK_TOKEN=x # type: url\n"
        )
        report = check_env_contract(
            specs, {"DB_PASSWORD": raw, "SERVICE_APIKEY": raw, "CALLBACK_TOKEN": raw}
        )
        self.assertEqual(len(report.issues), 3)
        text = report.format()
        self.assertNotIn(raw, text)
        for issue in report.issues:
            self.assertNotIn(raw, repr(issue))
            self.assertTrue(issue.message.endswith(MASK))

    def test_raw_secret_values_never_in_any_output(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(EXAMPLE)
        candidate = {"API_TOKEN": raw, "DB_PASSWORD": raw, "OTHER_SECRET": raw, "PORT": "eighty"}
        report = check_env_contract(specs, candidate)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "MYAPIKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "HOMEPAGE", "MONKEY", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_spec_is_secret(self) -> None:
        self.assertTrue(EnvVarSpec("X", type="secret").is_secret)
        self.assertTrue(EnvVarSpec("AWS_SECRET_ACCESS_KEY").is_secret)
        self.assertFalse(EnvVarSpec("PORT", type="int").is_secret)


if __name__ == "__main__":
    unittest.main()
