import unittest

from repo_ready.env_contract_checker_d25o4_181 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # not a comment"
PORT=8080            # type: int
DEBUG='false'        # type: bool, optional
API_URL=https://api.example.test  # type: url
API_TOKEN=           # type: secret
DB_PASSWORD=changeme
COLOR=red#blue
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.test/v1",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "COLOR": "green",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "API_TOKEN", "DB_PASSWORD", "COLOR"],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(self.specs["DEBUG"].default, "false")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"  # type: str\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi"\n')

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(self.specs["COLOR"].default, "red#blue")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "API_TOKEN": "secret",
                "DB_PASSWORD": "str",
                "COLOR": "str",
            },
        )

    def test_optional_annotation(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_secret_detection(self) -> None:
        self.assertTrue(self.specs["API_TOKEN"].secret)
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_spec_repr_hides_default(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["DB_PASSWORD"]))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_line_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("# header\nhunter2 is not an assignment\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('NAME="open\n')

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'PORT'"):
            parse_env_example("PORT=1\nPORT=2\n")


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract satisfied")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "API_URL")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(item.kind, item.key) for item in report.diagnostics],
            [(MISSING, "API_URL"), (MISSING, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(item.kind, item.key) for item in report.diagnostics],
            [(EXTRA, "ALPHA"), (EXTRA, "ZETA")],
        )

    def test_allow_extra(self) -> None:
        candidate = dict(VALID, PATH="/usr/bin")
        self.assertTrue(check_env_contract(self.specs, candidate, allow_extra=["PATH"]).ok)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(item.kind, item.key, item.expected, item.value) for item in report.diagnostics],
            [
                (TYPE_MISMATCH, "API_URL", "url", "not a url"),
                (TYPE_MISMATCH, "DEBUG", "bool", "maybe"),
                (TYPE_MISMATCH, "PORT", "int", "eighty"),
            ],
        )
        self.assertIn("key 'PORT' expects int, got 'eighty'", report.format())

    def test_accepted_type_values(self) -> None:
        specs = {
            "COUNT": EnvVarSpec("COUNT", "int"),
            "FLAG": EnvVarSpec("FLAG", "bool"),
            "SITE": EnvVarSpec("SITE", "url"),
        }
        for count, flag, site in [("-3", "YES", "http://localhost:80"), ("+0", "off", "redis://cache/0")]:
            with self.subTest(count=count, flag=flag, site=site):
                report = check_env_contract(specs, {"COUNT": count, "FLAG": flag, "SITE": site})
                self.assertTrue(report.ok)

    def test_diagnostics_sorted_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_KEY="1")
        del candidate["APP_NAME"]
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(item.kind, item.key) for item in report.diagnostics],
            [(MISSING, "APP_NAME"), (EXTRA, "EXTRA_KEY"), (TYPE_MISMATCH, "PORT")],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        candidate = dict(VALID, PORT="x", B_EXTRA="1", A_EXTRA="2")
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            check_env_contract(self.specs, reordered),
        )


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "AWS_SECRET_ACCESS_KEY", "PRIVATE_KEY", "github_token"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked(self) -> None:
        specs = parse_env_example("SIGNING_SEED=  # type: secret\n")
        report = check_env_contract(specs, {"SIGNING_SEED": ""})
        (diagnostic,) = report.diagnostics
        self.assertEqual(diagnostic.value, MASK)
        self.assertIn(MASK, diagnostic.message)

    def test_sensitive_named_value_never_appears(self) -> None:
        raw = "sk-" + "live" + "-" + "x1y2" * 4
        specs = {"STRIPE_API_KEY": EnvVarSpec("STRIPE_API_KEY", "int")}
        report = check_env_contract(specs, {"STRIPE_API_KEY": raw})
        (diagnostic,) = report.diagnostics
        self.assertEqual(diagnostic.kind, TYPE_MISMATCH)
        self.assertEqual(diagnostic.value, MASK)
        for text in (diagnostic.message, repr(diagnostic), repr(report), report.format()):
            self.assertNotIn(raw, text)

    def test_extra_and_missing_diagnostics_carry_no_values(self) -> None:
        specs = parse_env_example("API_TOKEN=  # type: secret\n")
        report = check_env_contract(specs, {"ADMIN_PASSWORD": "hunter2"})
        self.assertEqual(
            [(item.kind, item.key, item.value) for item in report.diagnostics],
            [(MISSING, "API_TOKEN", None), (EXTRA, "ADMIN_PASSWORD", None)],
        )
        self.assertNotIn("hunter2", repr(report))
        self.assertNotIn("hunter2", report.format())


if __name__ == "__main__":
    unittest.main()
