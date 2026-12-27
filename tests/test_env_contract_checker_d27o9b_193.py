import unittest

from repo_ready.env_contract_checker_d27o9b_193 import (
    MASK,
    ContractReport,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8000            # type: int
DEBUG=false          # type: bool, optional
DATABASE_URL="postgres://localhost/app # not a comment"  # type: url
SIGNING_KEY='changeme'   # type: secret
DB_PASSWORD=             # sensitive by name

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
            },
        )

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(
            self.specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, 2, "demo")
        )

    def test_example_values_unquoted_and_comments_stripped(self) -> None:
        examples = {name: spec.example for name, spec in self.specs.items()}
        self.assertEqual(
            examples,
            {
                "APP_NAME": "demo",
                "PORT": "8000",
                "DEBUG": "false",
                "DATABASE_URL": "postgres://localhost/app # not a comment",
                "SIGNING_KEY": "changeme",
                "DB_PASSWORD": "",
            },
        )

    def test_example_value_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_KEY"]))

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        specs = parse_env_example('URL="http://h/#frag"  # type: url\n')
        self.assertEqual(specs["URL"].type, "url")
        self.assertEqual(specs["URL"].example, "http://h/#frag")

    def test_annotation_without_value(self) -> None:
        specs = parse_env_example("COUNT=# type: int\n")
        self.assertEqual(specs["COUNT"].type, "int")

    def test_sensitive_property(self) -> None:
        self.assertTrue(self.specs["SIGNING_KEY"].sensitive)
        self.assertTrue(self.specs["DB_PASSWORD"].sensitive)
        self.assertFalse(self.specs["PORT"].sensitive)

    def test_malformed_line_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("OK=1\nnot an assignment hunter2\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_quoted_value_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('A="x" y\n')


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            report.diagnostics,
            (
                Diagnostic("missing", "APP_NAME", "required key is not set"),
                Diagnostic("missing", "PORT", "required key is not set"),
            ),
        )

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "ZED": "1", "ALPHA": "x"})
        self.assertEqual([d.kind for d in report.diagnostics], ["extra", "extra"])
        self.assertEqual([d.key for d in report.diagnostics], ["ALPHA", "ZED"])
        self.assertIn("'x'", report.diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
        }
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(report.diagnostics[2].message, "expected int, got 'eighty'")

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=1  # type: int\nB=x  # type: bool\n")
        for n, b in [("-3", "YES"), ("+0", "off"), ("42", "1")]:
            self.assertTrue(check_env_contract(specs, {"N": n, "B": b}).ok)

    def test_report_ordering_is_deterministic(self) -> None:
        candidate = {"PORT": "x", "EXTRA": "1"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [d.kind for d in first.diagnostics],
            ["missing"] * 4 + ["type_mismatch", "extra"],
        )


class MaskingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "API_TOKEN=  # type: int\n"
            "DB_PASSWORD=  # type: url\n"
            "CODE=  # type: secret\n"
        )
        self.raw = "s3cr3t-" + "value" * 3

    def assert_masked(self, report: ContractReport) -> None:
        self.assertFalse(report.ok)
        text = report.format()
        self.assertNotIn(self.raw, text)
        for diagnostic in report.diagnostics:
            self.assertNotIn(self.raw, repr(diagnostic))
            self.assertIn(MASK, diagnostic.message)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        report = check_env_contract(
            self.specs, {"API_TOKEN": self.raw, "DB_PASSWORD": self.raw, "CODE": "x"}
        )
        self.assertEqual(len(report.diagnostics), 2)
        self.assert_masked(report)

    def test_extra_sensitive_key_is_masked(self) -> None:
        candidate = {"API_TOKEN": "1", "DB_PASSWORD": "https://h", "CODE": "x"}
        candidate["AWS_SECRET_ACCESS_KEY"] = self.raw
        report = check_env_contract(self.specs, candidate)
        self.assertEqual([d.key for d in report.diagnostics], ["AWS_SECRET_ACCESS_KEY"])
        self.assert_masked(report)

    def test_is_sensitive_name(self) -> None:
        for name in ("GITHUB_TOKEN", "db_password", "STRIPE_API_KEY", "CLIENT_SECRET"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DATABASE_URL", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("8080", False), "'8080'")


if __name__ == "__main__":
    unittest.main()
