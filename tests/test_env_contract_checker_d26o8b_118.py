import textwrap
import unittest

from repo_ready.env_contract_checker_d26o8b_118 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"
    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    SITE_URL='https://example.com/#home'  # type: url
    SIGNING_SEED=        # type: secret
    DB_PASSWORD=changeme
    GREETING="say \\"hi\\" # not a comment"
    """
)

# Stand-in secret values; never realistic credentials.
SEED_VALUE = "hunter2-" + "seed"
PASSWORD_VALUE = "hunter2-" + "pw"

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "SITE_URL": "https://example.org",
    "SIGNING_SEED": SEED_VALUE,
    "DB_PASSWORD": PASSWORD_VALUE,
    "GREETING": "hello",
}


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}

    def test_parses_keys_in_order(self) -> None:
        self.assertEqual(
            [spec.name for spec in parse_env_example(EXAMPLE)],
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SEED", "DB_PASSWORD", "GREETING"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["SIGNING_SEED"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(self.specs["GREETING"].type, "str")
        self.assertEqual(self.specs["SIGNING_SEED"].default, "")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_secret_detection(self) -> None:
        self.assertTrue(self.specs["SIGNING_SEED"].secret)
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_default_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["DB_PASSWORD"]))

    def test_comment_only_value(self) -> None:
        (spec,) = parse_env_example("TIMEOUT=#type: int\n")
        self.assertEqual((spec.default, spec.type), ("", "int"))

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        (spec,) = parse_env_example("COLOR=red#1\n")
        self.assertEqual(spec.default, "red#1")

    def test_errors(self) -> None:
        cases = {
            "NOT AN ENTRY\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            "1BAD=x\n": "invalid key",
            "A=1  # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" junk\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_missing(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        specs = (EnvVarSpec("PORT", "int"),)
        report = check_env_contract(specs, {"PORT": "x"})
        self.assertEqual([d.kind for d in report.diagnostics], ["type_mismatch"])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("missing_key", "APP_NAME"), ("missing_key", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZZZ="1", EXTRA_FLAG="on")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("extra_key", "EXTRA_FLAG"), ("extra_key", "ZZZ")],
        )
        self.assertIn("'on'", report.diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        cases = {
            "PORT": ["eighty", "8.5", ""],
            "DEBUG": ["maybe", "2"],
            "SITE_URL": ["example.com", "http://", "not a url"],
            "SIGNING_SEED": [""],
        }
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    report = check_env_contract(EXAMPLE, dict(VALID, **{key: value}))
                    self.assertEqual(
                        [(d.kind, d.key) for d in report.diagnostics],
                        [("type_mismatch", key)],
                    )

    def test_type_mismatch_message_shows_plain_value(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, PORT="eighty"))
        self.assertEqual(report.diagnostics[0].message, "expected int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        for value in ("-3", "+7", "0"):
            self.assertTrue(check_env_contract(EXAMPLE, dict(VALID, PORT=value)).ok)
        for value in ("TRUE", "off", "1", "No"):
            self.assertTrue(check_env_contract(EXAMPLE, dict(VALID, DEBUG=value)).ok)
        self.assertTrue(
            check_env_contract(EXAMPLE, dict(VALID, SITE_URL="postgres://db:5432/app")).ok
        )

    def test_diagnostics_are_deterministically_ordered(self) -> None:
        candidate = dict(VALID, AAA="1", PORT="x")
        del candidate["GREETING"]
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [d.kind for d in first.diagnostics],
            ["missing_key", "type_mismatch", "extra_key"],
        )
        self.assertEqual(
            first.format().splitlines()[0], "env contract: 3 problem(s)"
        )

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "SITE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("SESSION_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("SEED", "abc", secret=True), MASK)
        self.assertEqual(mask_value("PORT", "abc"), "'abc'")

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        specs = (EnvVarSpec("ADMIN_PASSWORD", "int"),)
        report = check_env_contract(specs, {"ADMIN_PASSWORD": PASSWORD_VALUE})
        self.assertEqual(report.diagnostics[0].message, f"expected int, got {MASK}")
        self.assertNotIn(PASSWORD_VALUE, report.format())

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        extra_token = "hunter2-" + "token"
        candidate = dict(
            VALID,
            PORT="nope",
            DB_PASSWORD=PASSWORD_VALUE,
            SIGNING_SEED=SEED_VALUE,
            STRAY_API_KEY=extra_token,
        )
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        outputs = [report.format(), repr(report)]
        outputs += [str(d) for d in report.diagnostics]
        for output in outputs:
            for raw in (PASSWORD_VALUE, SEED_VALUE, extra_token, "changeme"):
                self.assertNotIn(raw, output)
        extra = [d for d in report.diagnostics if d.key == "STRAY_API_KEY"]
        self.assertEqual(extra[0].message, f"undocumented key set to {MASK}")

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        example = "OPAQUE=  # type: secret\n"
        self.assertTrue(parse_env_example(example)[0].secret)
        self.assertTrue(check_env_contract(example, {"OPAQUE": "plain"}).ok)
        report = check_env_contract(example, {"OPAQUE": ""})
        self.assertEqual(report.diagnostics[0].message, f"expected secret, got {MASK}")


if __name__ == "__main__":
    unittest.main()
