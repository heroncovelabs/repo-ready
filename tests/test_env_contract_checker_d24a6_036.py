import unittest

from repo_ready.env_contract_checker_d24a6_036 import (
    MASK,
    check_env_contract,
    format_diagnostics,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export PORT=8000            # type: int
DEBUG=false                 # type: bool, optional
SITE_URL="https://example.com/#home"  # type: url
API_TOKEN='changeme'        # type: secret
DB_PASSWORD=                # sensitive by name
GREETING=hello # a plain comment
"""

VALID = {
    "PORT": "8080",
    "DEBUG": "yes",
    "SITE_URL": "https://example.org",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi there",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_order_with_types_and_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs), ["PORT", "DEBUG", "SITE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"]
        )
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8000")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].example, "changeme")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].example, "")
        self.assertIsNone(specs["DB_PASSWORD"].type)
        self.assertEqual(specs["GREETING"].example, "hello")
        self.assertIsNone(specs["GREETING"].type)
        self.assertTrue(specs["GREETING"].required)
        self.assertEqual(specs["GREETING"].line, 7)

    def test_inline_comment_needs_leading_whitespace_or_empty_value(self) -> None:
        specs = parse_env_example("EMPTY=# type: int\nTAG=a#b # type: secret\n")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")

    def test_ignores_blank_and_comment_lines(self) -> None:
        self.assertEqual(parse_env_example("\n   \n# KEY=1\n  # other\n"), {})

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_rejects_malformed_lines(self) -> None:
        for text in ("NOT AN ASSIGNMENT\n", "KEY='open\n", 'KEY="a" junk\n', "A=1\nA=2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "GREETING")}
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("missing", "GREETING"), ("missing", "PORT")])

    def test_extra_undocumented_keys_reported_without_value(self) -> None:
        candidate = dict(VALID, ZEBRA="stripes", AWS_SECRET_ACCESS_KEY="hunter2")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [("extra", "AWS_SECRET_ACCESS_KEY"), ("extra", "ZEBRA")],
        )
        self.assertTrue(all(d.value is None for d in diagnostics))
        output = format_diagnostics(diagnostics)
        self.assertNotIn("stripes", output)
        self.assertNotIn("hunter2", output)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key, d.value) for d in diagnostics],
            [
                ("type_mismatch", "DEBUG", "maybe"),
                ("type_mismatch", "PORT", "eighty"),
                ("type_mismatch", "SITE_URL", "not a url"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", format_diagnostics(diagnostics))

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for candidate in (
            {"N": "-42", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(check_env_contract(specs, candidate), [])

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))

    def test_output_is_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["GREETING"]
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.specs, candidate), check_env_contract(self.specs, reordered)
        )


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_MATERIAL=x # type: secret\n")
        diagnostics = check_env_contract(specs, {"SIGNING_MATERIAL": ""})
        self.assertEqual([(d.code, d.value) for d in diagnostics], [("type_mismatch", MASK)])

    def test_sensitive_named_values_are_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(
            "DB_PASSWORD=1 # type: int\nAPI_KEY=1 # type: int\n"
            "AUTH_TOKEN=1 # type: bool\nOAUTH_CALLBACK=x # type: url\n"
        )
        candidate = {name: raw for name in specs}
        diagnostics = check_env_contract(specs, candidate)
        self.assertEqual(len(diagnostics), 4)
        output = format_diagnostics(diagnostics)
        for d in diagnostics:
            self.assertEqual(d.value, MASK)
            self.assertNotIn(raw, d.message)
            self.assertNotIn(raw, repr(d))
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("WORKERS=4 # type: int\n")
        diagnostics = check_env_contract(specs, {"WORKERS": "many"})
        self.assertEqual(diagnostics[0].value, "many")


if __name__ == "__main__":
    unittest.main()
