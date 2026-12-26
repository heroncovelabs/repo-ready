import os
import pathlib
import tempfile
import unittest

from repo_ready.env_contract_checker_d26o8b_166 import (
    ANNOTATION_TYPES,
    EXTRA_KEY,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EnvCheckReport,
    EnvSpec,
    check_env,
    check_env_file,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT="8080"  # type: int
export DEBUG=true # type: bool
APP_NAME=Repo Ready
API_TOKEN='s3cr3t # not a comment'  # type: secret
"""

GOOD_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "no",
    "APP_NAME": "Demo",
    "API_TOKEN": "abc123",
}


def kinds(report: EnvCheckReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestParseExample(unittest.TestCase):
    def test_parses_names_values_types_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(list(specs), ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN"])
        self.assertEqual(specs["DATABASE_URL"], EnvSpec("DATABASE_URL", "url", "postgres://localhost:5432/app", 2))
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "integer", "8080", 3))
        self.assertEqual(specs["DEBUG"], EnvSpec("DEBUG", "boolean", "true", 4))
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "string", "Repo Ready", 5))
        self.assertEqual(specs["API_TOKEN"], EnvSpec("API_TOKEN", "secret", "s3cr3t # not a comment", 6))

    def test_annotation_map(self) -> None:
        self.assertEqual(
            dict(ANNOTATION_TYPES),
            {"int": "integer", "bool": "boolean", "url": "url", "secret": "secret"},
        )

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("\n# only a comment\n\n"), {})

    def test_bom_and_crlf_are_tolerated(self) -> None:
        specs = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(list(specs), ["A", "B"])
        self.assertEqual(specs["B"].line, 2)

    def test_empty_value_is_allowed(self) -> None:
        self.assertEqual(parse_env_example("A=\n")["A"].example, "")

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("A=x#y\n")["A"].example, "x#y")

    def test_inline_annotation_with_spaces(self) -> None:
        self.assertEqual(parse_env_example("N=5   #   type:   int  \n")["N"].type, "integer")

    def test_unannotated_inline_comment_is_dropped(self) -> None:
        spec = parse_env_example("A=value  # just a note\n")["A"]
        self.assertEqual((spec.type, spec.example), ("string", "value"))

    def test_malformed_line_raises(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", "A=\"open\n", "A='x' junk\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1  # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestSensitivity(unittest.TestCase):
    def test_annotated_secret_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "github_token", "Client_Secret", "AWS_CREDENTIAL", "PRIVATE_KEY", "STRIPE_APIKEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))

    def test_plain_names_are_not_sensitive(self) -> None:
        for name in ["PORT", "APP_NAME", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name, "url"))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "8080", "integer"), "8080")
        self.assertEqual(mask_value("PORT", "8080", "secret"), MASK)

    def test_spec_repr_hides_example(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter22\n")["API_TOKEN"]
        self.assertNotIn("hunter22", repr(spec))
        self.assertTrue(spec.sensitive)


class TestValidConfig(unittest.TestCase):
    def test_good_env_has_no_findings(self) -> None:
        report = check_env(EXAMPLE, GOOD_ENV)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 5)
        self.assertEqual(report.render(), "")

    def test_empty_example_and_empty_env(self) -> None:
        report = check_env("", {})
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 0)

    def test_empty_string_value_for_string_type_is_accepted(self) -> None:
        report = check_env("NAME=x\n", {"NAME": ""})
        self.assertTrue(report.ok)

    def test_boolean_values_accepted(self) -> None:
        for value in ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"]:
            with self.subTest(value=value):
                self.assertTrue(check_env("F=x  # type: bool\n", {"F": value}).ok)

    def test_integer_values_accepted(self) -> None:
        for value in ["0", "-42", "+7", "0012"]:
            with self.subTest(value=value):
                self.assertTrue(check_env("N=1  # type: int\n", {"N": value}).ok)

    def test_url_values_accepted(self) -> None:
        for value in ["https://x.io", "postgres://u:p@h:5432/db"]:
            with self.subTest(value=value):
                self.assertTrue(check_env("U=a  # type: url\n", {"U": value}).ok)

    def test_mapping_order_does_not_change_result(self) -> None:
        forward = check_env(EXAMPLE, GOOD_ENV)
        backward = check_env(EXAMPLE, dict(reversed(GOOD_ENV.items())))
        self.assertEqual(forward, backward)

    def test_report_is_frozen(self) -> None:
        report = check_env("", {})
        with self.assertRaises(AttributeError):
            report.checked = 3  # type: ignore[misc]


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        env = dict(GOOD_ENV)
        del env["PORT"]
        report = check_env(EXAMPLE, env)
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        finding = report.findings[0]
        self.assertEqual(finding.variable, "PORT")
        self.assertIn("line 3", finding.detail)
        self.assertFalse(report.ok)

    def test_all_missing_keys_are_reported_in_order(self) -> None:
        report = check_env("B=1\nA=2\n", {})
        self.assertEqual([(f.kind, f.variable) for f in report.findings], [(MISSING_REQUIRED, "A"), (MISSING_REQUIRED, "B")])

    def test_extra_undocumented_key(self) -> None:
        env = dict(GOOD_ENV, UNDOCUMENTED="1")
        report = check_env(EXAMPLE, env)
        self.assertEqual(kinds(report), [EXTRA_KEY])
        self.assertEqual(report.findings[0].variable, "UNDOCUMENTED")
        self.assertFalse(report.ok)

    def test_missing_and_extra_are_sorted_missing_first(self) -> None:
        report = check_env("A=1\n", {"Z": "x"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED, EXTRA_KEY])

    def test_empty_value_for_documented_int_is_type_mismatch(self) -> None:
        report = check_env("PORT=80  # type: int\n", {"PORT": ""})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])


class TestTypeErrors(unittest.TestCase):
    def test_invalid_values_per_type(self) -> None:
        cases = [
            ("N=1  # type: int\n", "N", "4.2"),
            ("N=1  # type: int\n", "N", "abc"),
            ("F=x  # type: bool\n", "F", "maybe"),
            ("U=a  # type: url\n", "U", "localhost"),
            ("U=a  # type: url\n", "U", "https://"),
        ]
        for example, name, value in cases:
            with self.subTest(example=example, value=value):
                report = check_env(example, {name: value})
                self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_mismatch_detail_names_type(self) -> None:
        report = check_env("PORT=80  # type: int\n", {"PORT": "eighty"})
        self.assertEqual(report.findings[0].variable, "PORT")
        self.assertIn("integer", report.findings[0].detail)
        self.assertIn("'eighty'", report.findings[0].detail)

    def test_type_mismatch_counts_as_failure(self) -> None:
        report = check_env("PORT=80  # type: int\n", {"PORT": "x"})
        self.assertFalse(report.ok)
        self.assertEqual(report.checked, 1)

    def test_findings_sorted_by_kind(self) -> None:
        report = check_env("A=1  # type: int\nB=1\n", {"A": "x", "Z": "1"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED, EXTRA_KEY, TYPE_MISMATCH])


class TestSecretMasking(unittest.TestCase):
    def test_secret_value_never_in_render(self) -> None:
        example = "API_TOKEN=x  # type: secret\nPORT=1  # type: int\n"
        raw = "s3cr3t-value"
        report = check_env(example, {"API_TOKEN": raw, "PORT": "bad"})
        rendered = report.render()
        self.assertNotIn(raw, rendered)
        self.assertNotIn(raw, repr(report))

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertNotIn(raw, report.render())
        self.assertIn(MASK, report.findings[0].detail)

    def test_secret_extra_key_name_is_reported_without_value(self) -> None:
        raw = "leaked-value"
        report = check_env("A=1\n", {"A": "1", "CLIENT_SECRET": raw})
        self.assertEqual(kinds(report), [EXTRA_KEY])
        self.assertNotIn(raw, report.render())

    def test_plain_mismatch_shows_value(self) -> None:
        report = check_env("PORT=1  # type: int\n", {"PORT": "eighty"})
        self.assertIn("'eighty'", report.findings[0].detail)


class TestRenderAndRecords(unittest.TestCase):
    def test_render_one_line_per_finding(self) -> None:
        report = check_env("A=1\n", {"Z": "x"})
        lines = report.render().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("missing_required: A: "))
        self.assertTrue(lines[1].startswith("extra_key: Z: "))

    def test_spec_is_frozen(self) -> None:
        spec = EnvSpec("A")
        with self.assertRaises(AttributeError):
            spec.type = "integer"  # type: ignore[misc]


class TestInputErrors(unittest.TestCase):
    def test_env_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_env_must_hold_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_example_errors_propagate(self) -> None:
        with self.assertRaises(ValueError):
            check_env("A=1\nA=2\n", {})


class TestFilePaths(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, ".env.example")
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(EXAMPLE)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_file_matches_text(self) -> None:
        self.assertEqual(parse_env_example_file(self.path), parse_env_example(EXAMPLE))

    def test_parse_file_accepts_pathlike(self) -> None:
        self.assertEqual(parse_env_example_file(pathlib.Path(self.path)), parse_env_example(EXAMPLE))

    def test_check_file_good_env(self) -> None:
        report = check_env_file(self.path, GOOD_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 5)

    def test_check_file_reports_problems(self) -> None:
        report = check_env_file(self.path, {"PORT": "x", "EXTRA": "1"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED] * 4 + [EXTRA_KEY, TYPE_MISMATCH])

    def test_empty_file(self) -> None:
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("")
        self.assertEqual(parse_env_example_file(self.path), {})

    def test_missing_file_raises_oserror(self) -> None:
        with self.assertRaises(OSError):
            parse_env_example_file(os.path.join(self.tmp.name, "absent"))
        with self.assertRaises(OSError):
            check_env_file(os.path.join(self.tmp.name, "absent"), {})

    def test_non_path_raises_type_error(self) -> None:
        for bad in [None, 42, b"bytes-path"]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_env_example_file(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    check_env_file(bad, {})  # type: ignore[arg-type]

    def test_malformed_file_raises_value_error(self) -> None:
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("not valid\n")
        with self.assertRaises(ValueError):
            parse_env_example_file(self.path)


if __name__ == "__main__":
    unittest.main()
