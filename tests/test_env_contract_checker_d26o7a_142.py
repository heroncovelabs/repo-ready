import unittest

from repo_ready.env_contract_checker_d26o7a_142 import (
    KIND_EXTRA,
    KIND_MISSING,
    KIND_TYPE,
    MASK,
    EnvContractError,
    check_env,
    is_sensitive_key,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# App settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false  # type: bool
API_URL="https://api.example.com" # type: url
DATABASE_URL=
SECRET_KEY=  # type: secret
export REGION='us-east-1'
GREETING="say \\"hi\\""
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.com",
    "DATABASE_URL": "postgres://u:p@db/x",
    "SECRET_KEY": "s3cr3t-value-xyz",
    "REGION": "us-east-1",
    "GREETING": 'say "hi"',
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertNotIn("# App", self.contract.specs)
        self.assertEqual(set(self.contract.specs), {
            "APP_NAME", "PORT", "DEBUG", "API_URL", "DATABASE_URL", "SECRET_KEY", "REGION", "GREETING",
        })

    def test_inline_type_annotations_parsed(self) -> None:
        self.assertEqual(self.contract.specs["PORT"].type, "int")
        self.assertEqual(self.contract.specs["DEBUG"].type, "bool")
        self.assertEqual(self.contract.specs["API_URL"].type, "url")
        self.assertEqual(self.contract.specs["SECRET_KEY"].type, "secret")
        self.assertIsNone(self.contract.specs["APP_NAME"].type)

    def test_quoted_values_and_export_prefix(self) -> None:
        self.assertIn("REGION", self.contract.specs)
        self.assertFalse(self.contract.specs["REGION"].required)
        self.assertIn("GREETING", self.contract.specs)

    def test_empty_example_value_is_required(self) -> None:
        self.assertTrue(self.contract.specs["DATABASE_URL"].required)
        self.assertTrue(self.contract.specs["SECRET_KEY"].required)
        self.assertFalse(self.contract.specs["PORT"].required)

    def test_unknown_type_annotation_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("NOT A KEY VALUE\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')

    def test_parse_error_does_not_leak_value(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('DB_PASSWORD="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env(parse_env_example(EXAMPLE), VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: OK")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DEBUG", "REGION", "GREETING")}
        self.assertTrue(check_env(parse_env_example(EXAMPLE), candidate).ok)


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_missing_required_key_reported(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DATABASE_URL"}
        report = check_env(self.contract, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(KIND_MISSING, "DATABASE_URL")])

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env(self.contract, {**VALID, "DATABASE_URL": ""})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(KIND_MISSING, "DATABASE_URL")])

    def test_missing_required_secret_reported(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "SECRET_KEY"}
        kinds = [(f.kind, f.key) for f in check_env(self.contract, candidate).findings]
        self.assertEqual(kinds, [(KIND_MISSING, "SECRET_KEY")])

    def test_extra_undocumented_key_reported(self) -> None:
        report = check_env(self.contract, {**VALID, "ROGUE_FLAG": "1"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(KIND_EXTRA, "ROGUE_FLAG")])

    def test_extra_sensitive_key_value_not_rendered(self) -> None:
        report = check_env(self.contract, {**VALID, "STRIPE_API_KEY": "sk_live_abc123"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(KIND_EXTRA, "STRIPE_API_KEY")])
        self.assertNotIn("sk_live_abc123", report.render())

    def test_findings_are_deterministic(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2"}
        first = check_env(self.contract, candidate).render()
        self.assertEqual(first, check_env(self.contract, candidate).render())
        keys = [f.key for f in check_env(self.contract, candidate).findings]
        self.assertEqual(keys, sorted(keys))


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def _type_keys(self, **overrides: str) -> list[str]:
        report = check_env(self.contract, {**VALID, **overrides})
        return [f.key for f in report.findings if f.kind == KIND_TYPE]

    def test_int_accepts_signed_digits(self) -> None:
        self.assertEqual(self._type_keys(PORT="-5"), [])

    def test_int_rejects_text(self) -> None:
        self.assertEqual(self._type_keys(PORT="eighty"), ["PORT"])

    def test_bool_accepts_common_spellings(self) -> None:
        for v in ("yes", "0", "OFF"):
            self.assertEqual(self._type_keys(DEBUG=v), [], v)

    def test_bool_rejects_other_values(self) -> None:
        self.assertEqual(self._type_keys(DEBUG="maybe"), ["DEBUG"])

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertEqual(self._type_keys(API_URL="api.example.com"), ["API_URL"])
        self.assertEqual(self._type_keys(API_URL="https://"), ["API_URL"])

    def test_type_error_message_names_expected_type(self) -> None:
        report = check_env(self.contract, {**VALID, "PORT": "eighty"})
        self.assertIn("expected int", report.render())
        self.assertIn("eighty", report.render())

    def test_untyped_key_accepts_anything(self) -> None:
        self.assertEqual(check_env(self.contract, {**VALID, "APP_NAME": "x y z"}).findings, ())


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_secret_annotated_value_masked_in_type_error(self) -> None:
        # secret type accepts any value, so force a type error through a url key with a secret-like name
        contract = parse_env_example("AUTH_TOKEN= # type: url\n")
        report = check_env(contract, {"AUTH_TOKEN": "tok-RAW-VALUE-1"})
        self.assertEqual([f.kind for f in report.findings], [KIND_TYPE])
        self.assertNotIn("tok-RAW-VALUE-1", report.render())
        self.assertIn(MASK, report.render())

    def test_secret_annotated_value_never_rendered(self) -> None:
        contract = parse_env_example("SIGNING= # type: secret\nPORT=1 # type: int\n")
        report = check_env(contract, {"SIGNING": "RAW-SIGN-SECRET-7", "PORT": "abc"})
        self.assertEqual([f.kind for f in report.findings], [KIND_TYPE])
        self.assertNotIn("RAW-SIGN-SECRET-7", report.render())

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        contract = parse_env_example("DB_PASSWORD=x # type: int\n")
        report = check_env(contract, {"DB_PASSWORD": "hunter2-raw"})
        self.assertEqual(len(report.findings), 1)
        self.assertNotIn("hunter2-raw", report.render())
        self.assertIn(MASK, report.render())

    def test_sensitive_named_extra_value_never_rendered(self) -> None:
        report = check_env(self.contract, {**VALID, "GITHUB_TOKEN": "ghp_RAWVALUE"})
        self.assertNotIn("ghp_RAWVALUE", report.render())
        self.assertTrue(report.findings[0].sensitive)

    def test_sensitive_named_key_flagged_sensitive_in_missing(self) -> None:
        contract = parse_env_example("CLIENT_SECRET=\n")
        report = check_env(contract, {})
        self.assertEqual(report.findings[0].kind, KIND_MISSING)
        self.assertTrue(report.findings[0].sensitive)

    def test_url_credentials_removed_from_non_sensitive_display(self) -> None:
        contract = parse_env_example("MIRROR= # type: url\n")
        report = check_env(contract, {"MIRROR": "//user:pw-RAW@host"})
        self.assertEqual([f.kind for f in report.findings], [KIND_TYPE])
        self.assertNotIn("pw-RAW", report.render())
        self.assertIn("//***@host", report.render())

    def test_is_sensitive_key_names(self) -> None:
        for name in ("DB_PASSWORD", "api-key", "AWS_SECRET_ACCESS_KEY", "authToken", "private_key"):
            self.assertTrue(is_sensitive_key(name), name)
        for name in ("PORT", "APP_NAME", "DATABASE_URL"):
            self.assertFalse(is_sensitive_key(name), name)

    def test_mask_value_hides_secret_type_regardless_of_name(self) -> None:
        self.assertEqual(mask_value("PLAIN", "abc", "secret"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc"), "abc")


if __name__ == "__main__":
    unittest.main()
