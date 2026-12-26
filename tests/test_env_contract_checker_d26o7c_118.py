import unittest

from repo_ready.env_contract_checker_d26o7c_118 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    check_env_example,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8000  # type: int
DEBUG="false" # type: bool, optional
SERVICE_URL='https://example.com/api'  # type: url
SIGNING_SEED=  # type: secret
DB_PASSWORD=changeme
GREETING="say \\"hi\\" # not a comment"
COLOR=#fff
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "SERVICE_URL": "https://service.internal:9000/v1",
    "SIGNING_SEED": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hello",
    "COLOR": "blue",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_values_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_SEED", "DB_PASSWORD", "GREETING", "COLOR"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo", "str", True, 2))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8000", "int", True, 3))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "false", "bool", False, 4))
        self.assertEqual(specs["SERVICE_URL"].example, "https://example.com/api")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SEED"].example, "")
        self.assertEqual(specs["SIGNING_SEED"].type, "secret")
        self.assertEqual(specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(specs["COLOR"].example, "")

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        specs = parse_env_example("TAG=v1#2 # trailing\n")
        self.assertEqual(specs["TAG"].example, "v1#2")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb'\n")
        self.assertEqual(specs["RAW"].example, "a\\nb")

    def test_blank_lines_and_comments_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n   \n# only comments\n  # indented\n"), {})

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "no equals sign hunter2\n": "expected KEY=value",
            "1BAD=hunter2\n": "invalid key",
            'API_TOKEN="hunter2\n': "unterminated double-quoted",
            "API_TOKEN='hunter2\n": "unterminated single-quoted",
            'API_TOKEN="hunter2" junk\n': "unexpected text",
            "A=1\nA=2\n": "duplicate key",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(fragment, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_example(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_example(EXAMPLE, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_example(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing", "APP_NAME"), ("missing", "PORT")])
        self.assertIn("PORT: required key is missing", report.format())

    def test_extra_undocumented_keys_never_show_values(self) -> None:
        candidate = dict(VALID, ZEBRA="stripes", AAA_EXTRA="visible?")
        report = check_env_example(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra", "AAA_EXTRA"), ("extra", "ZEBRA")])
        self.assertNotIn("stripes", report.format())
        self.assertNotIn("visible?", report.format())

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="80a", DEBUG="maybe", SERVICE_URL="not a url", SIGNING_SEED="")
        report = check_env_example(EXAMPLE, candidate)
        kinds = {f.key: f for f in report.findings}
        self.assertEqual(sorted(kinds), ["DEBUG", "PORT", "SERVICE_URL", "SIGNING_SEED"])
        self.assertTrue(all(f.kind == "type_mismatch" for f in report.findings))
        self.assertEqual(kinds["PORT"].message, "PORT: expected int, got '80a'")
        self.assertEqual(kinds["DEBUG"].message, "DEBUG: expected bool, got 'maybe'")
        self.assertEqual(kinds["SERVICE_URL"].message, "SERVICE_URL: expected url, got 'not a url'")
        self.assertEqual(kinds["SIGNING_SEED"].message, f"SIGNING_SEED: expected secret, got {MASK}")

    def test_type_validators_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n in ("0", "-12", "+7"):
            for b in ("TRUE", "no", "On", "1"):
                for u in ("http://localhost", "postgres://db:5432/app"):
                    with self.subTest(n=n, b=b, u=u):
                        self.assertTrue(check_env_contract(specs, {"N": n, "B": b, "U": u}).ok)

    def test_url_requires_scheme_and_host(self) -> None:
        specs = parse_env_example("U= # type: url\n")
        for value in ("example.com", "http://", "/relative/path", "1http://host"):
            with self.subTest(value=value):
                self.assertFalse(check_env_contract(specs, {"U": value}).ok)

    def test_findings_are_deterministic_and_sorted(self) -> None:
        candidate = {"PORT": "x", "ZZZ": "1", "AAA": "2"}
        first = check_env_example(EXAMPLE, candidate)
        second = check_env_example(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [f.key for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_non_string_candidate_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_example("PORT=1 # type: int\n", {"PORT": 1})


class MaskingTests(unittest.TestCase):
    def test_spec_sensitivity(self) -> None:
        specs = parse_env_example("SEED=x # type: secret\nDB_PASSWORD=x\nPORT=1 # type: int\n")
        self.assertTrue(specs["SEED"].sensitive)
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_sensitive_named_mismatch_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example("API_TOKEN=0 # type: int\nDB_PASSWORD=0 # type: url\n")
        report = check_env_contract(specs, {"API_TOKEN": raw, "DB_PASSWORD": raw})
        self.assertEqual(len(report.findings), 2)
        text = report.format()
        self.assertNotIn(raw, text)
        self.assertNotIn("hunter2", text)
        self.assertIn(f"API_TOKEN: expected int, got {MASK}", text)
        self.assertIn(f"DB_PASSWORD: expected url, got {MASK}", text)

    def test_secret_annotation_masks_innocuous_name(self) -> None:
        specs = {"SEED": EnvVarSpec("SEED", "", "secret")}
        report = check_env_contract(specs, {"SEED": ""})
        self.assertEqual(report.findings[0].message, f"SEED: expected secret, got {MASK}")

    def test_raw_values_never_appear_in_any_output(self) -> None:
        raw = "hunter2"
        candidate = dict(VALID, SIGNING_SEED="", DB_PASSWORD=raw, SESSION_COOKIE=raw)
        del candidate["PORT"]
        report = check_env_example(EXAMPLE, candidate)
        outputs = [report.format(), repr(report)] + [f.message for f in report.findings]
        for output in outputs:
            self.assertNotIn(raw, output)

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_KEY", "apikey", "DB_PASSWORD", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER", "PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SERVICE_URL", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
