import textwrap
import unittest

from repo_ready.env_contract_checker_d25o2_106 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_key,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false" # type: bool
    SERVICE_URL='https://example.invalid/api#frag'  # type: url
    SIGNING_KEY=changeme  # type: secret
    DB_PASSWORD=placeholder
    LOG_LEVEL=info  # optional
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SERVICE_URL": "https://api.example.invalid",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_types_and_defaults_in_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")

    def test_hash_inside_quotes_is_part_of_value(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.invalid/api#frag")

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        specs = parse_env_example("COLOR=#fff # type: str\n")
        self.assertEqual(specs["COLOR"].default, "#fff")

    def test_double_quoted_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\nnow"\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi"\nnow')

    def test_empty_values_and_comment_only_values(self) -> None:
        specs = parse_env_example("EMPTY=\nTOKEN= # type: secret\n")
        self.assertEqual(specs["EMPTY"].default, "")
        self.assertEqual(specs["TOKEN"].default, "")
        self.assertEqual(specs["TOKEN"].type, "secret")

    def test_optional_marker(self) -> None:
        specs = parse_env_example("WORKERS=4  # type: int, optional\n")
        self.assertFalse(specs["WORKERS"].required)
        self.assertEqual(specs["WORKERS"].type, "int")
        self.assertTrue(parse_env_example(EXAMPLE)["PORT"].required)

    def test_ignores_blank_and_comment_lines(self) -> None:
        self.assertEqual(parse_env_example("\n   \n# A=1\n  # B=2\n"), {})

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_rejects_malformed_lines_without_echoing_content(self) -> None:
        cases = {
            "hunter2\n": "expected KEY=VALUE",
            "1BAD=hunter2\n": "invalid key name",
            'A="hunter2\n': "unterminated quoted value",
            'A="x" hunter2\n': "unexpected text after quoted value",
            "A=1\nA=2\n": "line 2: duplicate key",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message) as caught:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("SIGNING_KEY=hunter2  # type: secret\n")["SIGNING_KEY"]
        self.assertNotIn("hunter2", repr(spec))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(format_report(check_env_contract(EXAMPLE, VALID)), "OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_set_or_missing(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in {"PORT", "APP_NAME"}}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(findings[0].message, "APP_NAME is required but not set")

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "ZETA": "1", "ALPHA": "2"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertIn("not documented", findings[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SERVICE_URL": "not a url",
            "SIGNING_KEY": "",
        }
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SERVICE_URL"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "PORT expected int, got 'eighty'")
        self.assertEqual(messages["DEBUG"], "DEBUG expected bool, got 'maybe'")
        self.assertEqual(messages["SIGNING_KEY"], f"SIGNING_KEY expected secret, got {MASK}")

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n, b, u in [("-3", "yes", "postgres://db:5432/app"), ("+7", "Off", "http://localhost")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b, "U": u}), [])

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        candidate = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "1", "DEBUG": "no"}
        kinds = [f.kind for f in check_env_contract(EXAMPLE, candidate)]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))

    def test_deterministic_regardless_of_candidate_order(self) -> None:
        candidate = {**VALID, "PORT": "x", "NEW": "1"}
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate), check_env_contract(EXAMPLE, reversed_candidate)
        )

    def test_rejects_non_string_candidate_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})  # type: ignore[dict-item]


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_key(name))
        for name in ["PORT", "APP_NAME", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_key(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("PORT", "80"), "'80'")
        secret_spec = EnvVarSpec("OPAQUE", "secret")
        self.assertEqual(mask_value("OPAQUE", "hunter2", secret_spec), MASK)

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        findings = check_env_contract("OPAQUE=x  # type: secret\n", {"OPAQUE": ""})
        self.assertEqual(findings[0].message, f"OPAQUE expected secret, got {MASK}")

    def test_sensitive_name_masked_even_when_annotated_otherwise(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        report = format_report(check_env_contract("AWS_ACCESS_KEY_ID=x  # type: int\n", {"AWS_ACCESS_KEY_ID": raw}))
        self.assertNotIn(raw, report)
        self.assertEqual(report, f"type_mismatch: AWS_ACCESS_KEY_ID expected int, got {MASK}")
        control = format_report(check_env_contract("OPAQUE=x  # type: int\n", {"OPAQUE": raw}))
        self.assertIn(repr(raw), control)

    def test_sensitive_named_values_masked_in_all_output(self) -> None:
        raw = "hunter2-" + "x" * 12
        example = "DB_PASSWORD=x  # type: int\nAPI_TOKEN=x  # type: url\n"
        candidate = {"DB_PASSWORD": raw, "API_TOKEN": raw, "UNDOCUMENTED_SECRET": raw}
        findings = check_env_contract(example, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(EXTRA, "UNDOCUMENTED_SECRET"), (TYPE_MISMATCH, "API_TOKEN"), (TYPE_MISMATCH, "DB_PASSWORD")],
        )
        outputs = [format_report(findings), *(f.message for f in findings), *(repr(f) for f in findings)]
        for output in outputs:
            self.assertNotIn(raw, output)
        self.assertEqual(format_report(findings).count(MASK), 2)


if __name__ == "__main__":
    unittest.main()
