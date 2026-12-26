import textwrap
import unittest

from repo_ready.env_contract_checker_d26o8b_193 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app"  # plain string
    PORT=8080 # type: int
    DEBUG=false # type: bool
    DATABASE_URL='postgres://localhost/db' # type: url
    SIGNING_KEY= # type: secret
    export API_TOKEN=changeme
    LOG_LEVEL=info # optional

    TIMEOUT=30 # type: int, optional
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SIGNING_KEY": "hunter2",
    "API_TOKEN": "tok-hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_order_and_skips_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_KEY",
                "API_TOKEN",
                "LOG_LEVEL",
                "TIMEOUT",
            ],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["SIGNING_KEY"].example, "")
        self.assertEqual(specs["API_TOKEN"].example, "changeme")

    def test_hash_inside_quotes_is_kept(self) -> None:
        specs = parse_env_example('A="x # y" # type: str\nB=\'p#q\'\nC=a#b\n')
        self.assertEqual(specs["A"].example, "x # y")
        self.assertEqual(specs["B"].example, "p#q")
        self.assertEqual(specs["C"].example, "a#b")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw\\n\'\n')
        self.assertEqual(specs["A"].example, 'say "hi"\n')
        self.assertEqual(specs["B"].example, "raw\\n")

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertFalse(specs["TIMEOUT"].required)
        self.assertEqual(specs["TIMEOUT"].type, "int")
        self.assertEqual(specs["TIMEOUT"].line, 10)

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATE=1.5 # type: float\n")

    def test_malformed_lines_raise_without_echoing_values(self) -> None:
        cases = [
            "NOT A KEY VALUE",
            "1BAD=x",
            'A="hunter2',
            "A='hunter2",
            'A="hunter2" trailing',
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(format_report(report), "env contract: OK")

    def test_optional_keys_are_validated_when_present(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "TIMEOUT": "soon"})
        self.assertEqual(
            [(f.key, f.kind) for f in report.findings], [("TIMEOUT", "type_mismatch")]
        )

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["SIGNING_KEY"]
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [f.key for f in report.by_kind("missing_key")], ["PORT", "SIGNING_KEY"]
        )
        self.assertEqual(len(report.findings), 2)

    def test_extra_undocumented_keys(self) -> None:
        candidate = {**VALID, "ZETA": "1", "EXTRA_PASSWORD": "hunter2"}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [f.key for f in report.by_kind("undocumented_key")],
            ["EXTRA_PASSWORD", "ZETA"],
        )
        self.assertNotIn("hunter2", format_report(report))

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
        }
        report = check_env_contract(self.specs, candidate)
        mismatches = {f.key: f.message for f in report.by_kind("type_mismatch")}
        self.assertEqual(set(mismatches), {"PORT", "DEBUG", "DATABASE_URL"})
        self.assertEqual(mismatches["PORT"], "PORT: expected int, got 'eighty'")
        self.assertIn("expected bool", mismatches["DEBUG"])
        self.assertIn("expected url", mismatches["DATABASE_URL"])

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example(
            "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        )
        for n, b, u in [
            ("-5", "YES", "http://h"),
            ("+0", "off", "redis://cache:6379/0"),
        ]:
            with self.subTest(n=n, b=b, u=u):
                report = check_env_contract(specs, {"N": n, "B": b, "U": u})
                self.assertTrue(report.ok, report.findings)

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "SIGNING_KEY": ""})
        self.assertEqual(
            report.findings[0].message, f"SIGNING_KEY: expected secret, got {MASK}"
        )

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZZ": "1", "PORT": "x", "AA": "1"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(candidate.items())))
        self.assertEqual(first, second)
        keys = [(f.key, f.kind) for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID, "PORT": 8080})

    def test_format_report_lists_findings(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        text = format_report(check_env_contract(self.specs, candidate))
        self.assertEqual(
            text,
            "env contract: 1 problem(s)\n- [missing_key] PORT: required key is missing",
        )


class TestMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        spec = parse_env_example("SESSION_SEED=x # type: secret\n")["SESSION_SEED"]
        self.assertTrue(is_sensitive("SESSION_SEED", spec))
        self.assertEqual(mask_value("SESSION_SEED", "hunter2", spec), MASK)

    def test_sensitive_names_are_masked(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
                self.assertEqual(mask_value(name, "hunter2"), MASK)
        self.assertFalse(is_sensitive("PORT"))
        self.assertEqual(mask_value("PORT", "80"), "'80'")

    def test_raw_values_never_appear_in_diagnostics(self) -> None:
        raw = "hunter2-" + "x" * 12
        specs = parse_env_example(
            "DB_PASSWORD=x # type: int\n"
            "SIGNING_SEED=x # type: secret\n"
            "API_TOKEN=x # type: url\n"
            "PORT=1 # type: int\n"
        )
        candidate = {
            "DB_PASSWORD": raw,
            "SIGNING_SEED": "",
            "API_TOKEN": raw,
            "PORT": "nope",
            "UNDOCUMENTED_SECRET": raw,
            "UNDOCUMENTED_PLAIN": raw,
        }
        report = check_env_contract(specs, candidate)
        text = format_report(report)
        self.assertNotIn(raw, text)
        self.assertNotIn("hunter2", text)
        for finding in report.findings:
            self.assertNotIn(raw, finding.message)
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", text)
        self.assertIn(f"API_TOKEN: expected url, got {MASK}", text)
        self.assertIn("PORT: expected int, got 'nope'", text)

    def test_mask_does_not_leak_length(self) -> None:
        spec = EnvVarSpec("S", type="secret")
        self.assertEqual(mask_value("S", "a", spec), mask_value("S", "a" * 50, spec))


if __name__ == "__main__":
    unittest.main()
