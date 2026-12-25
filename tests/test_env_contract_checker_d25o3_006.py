import textwrap
import unittest

from repo_ready.env_contract_checker_d25o3_006 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false" # type: bool
    HOMEPAGE='https://example.com/#top' # type: url
    SIGNING_SALT=changeme # type: secret
    DB_PASSWORD=
    LOG_LEVEL=info # optional

    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "HOMEPAGE": "http://localhost:8000/app",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "swordfish",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_required_flags_in_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "SIGNING_SALT", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080"))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SIGNING_SALT"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["DB_PASSWORD"].required)

    def test_quoted_values_keep_hash_and_unescape(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment"\nB=\'lit\\n\' # type: int\nC="say \\"hi\\"\\n"\nD=a#b\n'
        )
        self.assertEqual(specs["A"].example, "x # not a comment")
        self.assertIsNone(specs["A"].type)
        self.assertEqual(specs["B"].example, "lit\\n")
        self.assertEqual(specs["B"].type, "int")
        self.assertEqual(specs["C"].example, 'say "hi"\n')
        self.assertEqual(specs["D"].example, "a#b")
        self.assertEqual(parse_env_example(EXAMPLE)["HOMEPAGE"].example, "https://example.com/#top")

    def test_comment_only_and_blank_input(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# just a comment\n\n   # another\n"), {})

    def test_combined_annotation_and_optional(self) -> None:
        spec = parse_env_example("WORKERS=4 # type: INT, optional\n")["WORKERS"]
        self.assertEqual(spec.type, "int")
        self.assertFalse(spec.required)

    def test_malformed_input_raises_without_echoing_values(self) -> None:
        cases = {
            "NOEQUALS\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "invalid key",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=x # type: float\n": "unknown type",
            "A=1\nA=2\n": "line 2: duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, expected):
                    parse_env_example(text)
        with self.assertRaises(ValueError) as caught:
            parse_env_example('TOKEN="hunter2 trailing\n')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("SIGNING_SALT=hunter2 # type: secret\n")["SIGNING_SALT"]
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_optional_key_may_be_set_or_absent(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, {**VALID_ENV, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "APP_NAME")}
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertIn("required", findings[0].message)

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID_ENV, "ZED": "1", "EXTRA": "2"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA_KEY, "EXTRA"), (EXTRA_KEY, "ZED")])
        self.assertNotIn("'2'", findings[0].message)

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "HOMEPAGE": "not a url",
            "SIGNING_SALT": "",
        }
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key, f.expected_type) for f in findings],
            [
                (TYPE_MISMATCH, "DEBUG", "bool"),
                (TYPE_MISMATCH, "HOMEPAGE", "url"),
                (TYPE_MISMATCH, "PORT", "int"),
                (TYPE_MISMATCH, "SIGNING_SALT", "secret"),
            ],
        )
        port = findings[2]
        self.assertEqual(port.shown_value, "'eighty'")
        self.assertEqual(port.message, "PORT value 'eighty' is not a valid int")

    def test_type_validators_accept_common_forms(self) -> None:
        example = "N=1 # type: int\nB=true # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-12", "B": "ON", "U": "postgres://db:5432/app"},
            {"N": " +3 ", "B": "0", "U": "https://example.com"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(example, env), [])
        for bad in ({"N": "1.5"}, {"B": "2"}, {"U": "example.com"}):
            env = {"N": "1", "B": "true", "U": "https://example.com", **bad}
            with self.subTest(bad=bad):
                self.assertEqual([f.kind for f in check_env_contract(example, env)], [TYPE_MISMATCH])

    def test_findings_sorted_by_kind_then_key_and_deterministic(self) -> None:
        env = {"PORT": "x", "ZZ": "1", **{k: v for k, v in VALID_ENV.items() if k not in ("PORT", "DEBUG")}}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.kind for f in first], [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH])
        self.assertEqual(
            format_findings(first).splitlines(),
            [
                "missing_key: DEBUG is required by .env.example but not set",
                "extra_key: ZZ is set but not documented in .env.example",
                "type_mismatch: PORT value 'x' is not a valid int",
            ],
        )

    def test_non_string_values_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID_ENV, "PORT": 8080})


class MaskingTests(unittest.TestCase):
    def test_is_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        # SALT has a harmless-looking name; only its annotation marks it secret.
        self.assertFalse(is_sensitive("SALT"))
        findings = check_env_contract("SALT=x # type: secret\n", {"SALT": ""})
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "SALT")])
        self.assertEqual(findings[0].shown_value, MASK)
        self.assertEqual(findings[0].message, f"SALT value {MASK} is not a valid secret")

    def test_sensitive_named_value_is_masked_everywhere(self) -> None:
        raw = "hunter2"
        example = "DB_PASSWORD=1234 # type: int\nAPI_TOKEN=x # type: url\n"
        env = {"DB_PASSWORD": raw, "API_TOKEN": raw + "-token", "STRIPE_SECRET": raw}
        findings = check_env_contract(example, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(EXTRA_KEY, "STRIPE_SECRET"), (TYPE_MISMATCH, "API_TOKEN"), (TYPE_MISMATCH, "DB_PASSWORD")],
        )
        outputs = [format_findings(findings)]
        for finding in findings:
            outputs.extend([finding.message, repr(finding), str(finding.to_dict())])
        for text in outputs:
            self.assertNotIn(raw, text)
        self.assertEqual(findings[2].message, f"DB_PASSWORD value {MASK} is not a valid int")
        self.assertEqual(findings[2].shown_value, MASK)


if __name__ == "__main__":
    unittest.main()
