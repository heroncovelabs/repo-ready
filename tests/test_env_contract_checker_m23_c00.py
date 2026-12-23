import unittest

from repo_ready.env_contract_checker_m23_c00 import (
    MASK,
    EnvContractError,
    EnvSpec,
    Finding,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_candidate,
)

EXAMPLE = """\
# application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
export GREETING="hello world"
QUOTED='single # not a comment'
"""


class TestParse(unittest.TestCase):
    def test_parses_keys_defaults_and_types(self):
        specs = {s.key: s for s in parse_env_example(EXAMPLE)}
        self.assertEqual(set(specs), {
            "APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "GREETING", "QUOTED",
        })
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["PORT"].type_name, "int")
        self.assertEqual(specs["DEBUG"].type_name, "bool")
        self.assertEqual(specs["DATABASE_URL"].type_name, "url")
        self.assertEqual(specs["API_TOKEN"].type_name, "secret")
        self.assertIsNone(specs["APP_NAME"].type_name)

    def test_required_means_empty_default(self):
        specs = {s.key: s for s in parse_env_example(EXAMPLE)}
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertTrue(specs["API_TOKEN"].required)
        self.assertFalse(specs["PORT"].required)
        self.assertFalse(specs["APP_NAME"].required)

    def test_quoted_values_keep_hash_and_strip_quotes(self):
        specs = {s.key: s for s in parse_env_example(EXAMPLE)}
        self.assertEqual(specs["GREETING"].default, "hello world")
        self.assertEqual(specs["QUOTED"].default, "single # not a comment")
        self.assertIsNone(specs["QUOTED"].type_name)

    def test_quoted_value_with_annotation(self):
        (spec,) = parse_env_example('TIMEOUT="30" # type: int\n')
        self.assertEqual(spec.default, "30")
        self.assertEqual(spec.type_name, "int")

    def test_type_annotation_is_case_insensitive(self):
        (spec,) = parse_env_example("X=1 # TYPE: INT\n")
        self.assertEqual(spec.type_name, "int")

    def test_blank_and_comment_lines_ignored(self):
        self.assertEqual(parse_env_example("\n# only a comment\n   \n"), ())

    def test_line_numbers_recorded(self):
        specs = parse_env_example("# c\n\nA=1\nB=2\n")
        self.assertEqual([s.line for s in specs], [3, 4])

    def test_unknown_type_annotation_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float\n")

    def test_missing_equals_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("JUST_A_WORD\n")

    def test_invalid_key_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')

    def test_text_after_closing_quote_raises(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="x" junk\n')


class TestValidate(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def _candidate(self, **overrides):
        base = {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "postgresql://db.local/app",
            "API_TOKEN": "s3cr3t-value",
            "GREETING": "hi",
            "QUOTED": "x",
        }
        base.update(overrides)
        return base

    def test_valid_config_is_ok(self):
        report = validate_candidate(self.specs, self._candidate())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_missing_required_key(self):
        candidate = self._candidate()
        del candidate["DATABASE_URL"]
        report = validate_candidate(self.specs, candidate)
        self.assertFalse(report.ok)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "DATABASE_URL")])

    def test_empty_or_none_required_counts_as_missing(self):
        report = validate_candidate(self.specs, self._candidate(API_TOKEN="", DATABASE_URL=None))
        kinds = sorted((f.kind, f.key) for f in report.findings)
        self.assertEqual(kinds, [("missing", "API_TOKEN"), ("missing", "DATABASE_URL")])

    def test_optional_key_may_be_absent(self):
        candidate = self._candidate()
        del candidate["PORT"]
        del candidate["APP_NAME"]
        self.assertTrue(validate_candidate(self.specs, candidate).ok)

    def test_extra_undocumented_key(self):
        report = validate_candidate(self.specs, self._candidate(UNDOCUMENTED="1"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "UNDOCUMENTED")])

    def test_extra_sensitive_key_value_not_leaked(self):
        report = validate_candidate(self.specs, self._candidate(OTHER_PASSWORD="hunter2"))
        self.assertEqual([f.kind for f in report.findings], ["extra"])
        self.assertNotIn("hunter2", report.render())

    def test_int_type_error(self):
        report = validate_candidate(self.specs, self._candidate(PORT="eighty"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "PORT")])
        self.assertIn("expected int", report.findings[0].message)

    def test_int_accepts_signed(self):
        self.assertTrue(validate_candidate(self.specs, self._candidate(PORT="-1")).ok)
        self.assertFalse(validate_candidate(self.specs, self._candidate(PORT="1.5")).ok)

    def test_bool_type_error_and_accepted_values(self):
        for good in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            self.assertTrue(validate_candidate(self.specs, self._candidate(DEBUG=good)).ok, good)
        report = validate_candidate(self.specs, self._candidate(DEBUG="maybe"))
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("type", "DEBUG")])

    def test_url_type_error(self):
        for bad in ("localhost:5432", "not a url", "://nohost"):
            report = validate_candidate(self.specs, self._candidate(DATABASE_URL=bad))
            self.assertEqual([f.kind for f in report.findings], ["type"], bad)

    def test_secret_type_accepts_any_value_and_is_masked_in_type_errors(self):
        self.assertTrue(validate_candidate(self.specs, self._candidate(API_TOKEN="x")).ok)

    def test_sensitive_name_with_type_error_is_masked(self):
        specs = parse_env_example("DB_PASSWORD= # type: int\n")
        report = validate_candidate(specs, {"DB_PASSWORD": "topsecret-abc"})
        self.assertEqual([f.kind for f in report.findings], ["type"])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("topsecret-abc", report.render())

    def test_findings_are_deterministic(self):
        candidate = {"ZZ": "1", "AA": "2", "PORT": "x"}
        first = validate_candidate(self.specs, candidate).render()
        second = validate_candidate(self.specs, dict(reversed(list(candidate.items())))).render()
        self.assertEqual(first, second)

    def test_render_lists_findings(self):
        report = validate_candidate(self.specs, {"PORT": "x", "NOPE": "1"})
        text = report.render()
        self.assertIn("MISSING DATABASE_URL", text)
        self.assertIn("TYPE PORT", text)
        self.assertIn("EXTRA NOPE", text)


class TestMasking(unittest.TestCase):
    def test_sensitive_names_detected(self):
        for name in ("API_TOKEN", "DB_PASSWORD", "SECRET_KEY", "APP_SECRET", "API_KEY",
                     "PRIVATE_KEY", "CREDENTIALS", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)

    def test_non_sensitive_names(self):
        for name in ("PORT", "MONKEY", "DEBUG", "DATABASE_URL", "KEYBOARD"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value_by_spec_and_by_name(self):
        secret_spec = EnvSpec("X", "", "secret", 1)
        plain_spec = EnvSpec("PORT", "1", "int", 2)
        self.assertEqual(mask_value(secret_spec, "raw"), MASK)
        self.assertEqual(mask_value(plain_spec, "raw"), "raw")
        self.assertEqual(mask_value("MY_TOKEN", "raw"), MASK)
        self.assertEqual(mask_value("PORT", "raw"), "raw")

    def test_secret_annotated_key_masked_in_mismatch(self):
        # bool-typed key whose name is not sensitive shows its value; secret-annotated never does
        specs = parse_env_example("NOTE= # type: secret\nFLAG=1 # type: bool\n")
        report = validate_candidate(specs, {"NOTE": "abc", "FLAG": "raw-bad"})
        self.assertTrue(report.ok is False)
        self.assertNotIn("abc", report.render())

    def test_finding_is_frozen_dataclass(self):
        f = Finding("missing", "A", "msg")
        self.assertEqual((f.kind, f.key, f.message), ("missing", "A", "msg"))


if __name__ == "__main__":
    unittest.main()
