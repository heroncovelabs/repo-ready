import unittest

from repo_ready.env_contract_checker_d24e1_112 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME="demo app"  # display name
export PORT=8080  # type: int
DEBUG=false # type: bool
API_URL= # type: url
SESSION_SECRET= # type: secret
DB_PASSWORD=
SIGNING_SEED='' # type: secret
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "API_URL": "https://api.example.test/v1",
    "SESSION_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
    "SIGNING_SEED": "hunter2",
}


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            specs,
            (
                EnvVarSpec("APP_NAME", "string", "demo app", 2),
                EnvVarSpec("PORT", "int", "8080", 3),
                EnvVarSpec("DEBUG", "bool", "false", 4),
                EnvVarSpec("API_URL", "url", "", 5),
                EnvVarSpec("SESSION_SECRET", "secret", "", 6),
                EnvVarSpec("DB_PASSWORD", "string", "", 7),
                EnvVarSpec("SIGNING_SEED", "secret", "", 8),
            ),
        )

    def test_required_means_empty_example_value(self) -> None:
        required = {spec.name for spec in parse_env_example(EXAMPLE) if spec.required}
        self.assertEqual(required, {"API_URL", "SESSION_SECRET", "DB_PASSWORD", "SIGNING_SEED"})

    def test_hash_inside_quotes_is_kept(self) -> None:
        (spec,) = parse_env_example("COLOR='#ff0000' # type: string\n")
        self.assertEqual((spec.default, spec.type), ("#ff0000", "string"))

    def test_hash_without_leading_space_is_part_of_value(self) -> None:
        (spec,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(spec.default, "page#top")

    def test_annotation_is_case_insensitive(self) -> None:
        (spec,) = parse_env_example("WORKERS=4 # Type: INT\n")
        self.assertEqual(spec.type, "int")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_raises_without_quoting_it(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("OK=1\nnot an assignment hunter2\n")
        self.assertIn("line 2", str(caught.exception))
        self.assertNotIn("hunter2", str(caught.exception))

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('NAME="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "after quoted value"):
            parse_env_example('NAME="a" b\n')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(None)  # type: ignore[arg-type]


class CheckTests(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        result = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())
        self.assertEqual(render_report(result), "env contract: ok\n")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in {"APP_NAME", "PORT", "DEBUG"}}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["API_URL"]
        del candidate["DB_PASSWORD"]
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key, f.value) for f in result.findings], [
            (MISSING_KEY, "API_URL", None),
            (MISSING_KEY, "DB_PASSWORD", None),
        ])

    def test_extra_undocumented_keys(self) -> None:
        result = check_env_contract(EXAMPLE, {**VALID, "ZETA": "z", "ALPHA": "a"})
        self.assertEqual([(f.kind, f.key, f.value) for f in result.findings], [
            (EXTRA_KEY, "ALPHA", "'a'"),
            (EXTRA_KEY, "ZETA", "'z'"),
        ])

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "API_URL": "not a url"}
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in result.findings], [
            (TYPE_MISMATCH, "API_URL"),
            (TYPE_MISMATCH, "DEBUG"),
            (TYPE_MISMATCH, "PORT"),
        ])
        self.assertEqual(result.findings[2].message, "PORT must be a valid int, got 'eighty'")

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"EXTRA": "x", **VALID, "PORT": "x"}
        del candidate["API_URL"]
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.kind for f in first.findings], [MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})  # type: ignore[dict-item]

    def test_non_mapping_candidate_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, [("PORT", "1")])  # type: ignore[arg-type]


class MaskingTests(unittest.TestCase):
    RAW = "sk_" + "live" + "_hunter2" * 3

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "AUTH", "AWS_SECRET_ACCESS_KEY", "PRIVATE_PEM"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("MONKEY_COUNT", "PORT", "KEYBOARD_LAYOUT", "AUTHOR"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        contract = f"SIGNING_SEED={self.RAW} # type: secret\nCIPHER_SALT= # type: secret\n"
        self.assertTrue(check_env_contract(contract, {"SIGNING_SEED": "hunter2", "CIPHER_SALT": "hunter2"}).ok)
        result = check_env_contract(contract, {"SIGNING_SEED": self.RAW, "CIPHER_SALT": ""})
        self.assertEqual([(f.kind, f.key, f.value) for f in result.findings], [
            (TYPE_MISMATCH, "CIPHER_SALT", MASK),
            (TYPE_MISMATCH, "SIGNING_SEED", MASK),
        ])
        self.assertEqual(result.findings[1].message, f"SIGNING_SEED must be a valid secret, got {MASK}")
        self.assertNotIn(self.RAW, repr(result))
        self.assertNotIn(self.RAW, render_report(result))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        result = check_env_contract("API_TOKEN_TTL= # type: int\nSERVICE_TOKEN= # type: url\n", {
            "API_TOKEN_TTL": self.RAW,
            "SERVICE_TOKEN": self.RAW,
        })
        self.assertEqual(len(result.findings), 2)
        for finding in result.findings:
            self.assertEqual(finding.value, MASK)
            self.assertIn(MASK, finding.message)
        self.assertNotIn(self.RAW, repr(result))
        self.assertNotIn(self.RAW, render_report(result))

    def test_extra_sensitive_keys_are_masked(self) -> None:
        result = check_env_contract(EXAMPLE, {**VALID, "STRIPE_API_KEY": self.RAW, "ADMIN_PASSWORD": self.RAW})
        self.assertEqual([(f.key, f.value) for f in result.findings], [
            ("ADMIN_PASSWORD", MASK),
            ("STRIPE_API_KEY", MASK),
        ])
        self.assertNotIn(self.RAW, repr(result))
        self.assertNotIn(self.RAW, render_report(result))

    def test_mask_has_fixed_length(self) -> None:
        short = check_env_contract("", {"A_TOKEN": "x"})
        long = check_env_contract("", {"A_TOKEN": "x" * 64})
        self.assertEqual(short.findings[0].message, long.findings[0].message)

    def test_report_lists_every_finding(self) -> None:
        candidate = {**VALID, "PORT": "x", "DB_PASSWORD": self.RAW, "EXTRA_SECRET": self.RAW}
        del candidate["API_URL"]
        report = render_report(check_env_contract(EXAMPLE, candidate))
        self.assertEqual(
            report,
            "env contract: 3 problem(s)\n"
            "missing_key: API_URL is required but not set\n"
            "type_mismatch: PORT must be a valid int, got 'x'\n"
            f"extra_key: EXTRA_SECRET is set to {MASK} but not documented in .env.example\n",
        )
        self.assertNotIn(self.RAW, report)


if __name__ == "__main__":
    unittest.main()
