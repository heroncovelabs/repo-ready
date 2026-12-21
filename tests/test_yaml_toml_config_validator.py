import unittest
from dataclasses import FrozenInstanceError

from repo_ready.yaml_toml_config_validator import (
    FORMATS,
    KINDS,
    TYPES,
    ConfigFinding,
    FieldSpec,
    parse_config_text,
    parse_schema,
    validate_config,
    validate_config_text,
)

SCHEMA = {
    "service.name": {"type": "string"},
    "service.port": {"type": "integer", "min": 1, "max": 65535},
    "service.visibility": {"type": "string", "enum": ["public repo", "private repo"]},
    "service.review": {"type": "string", "enum": ["Graded"], "required": False},
    "limits.timeout_s": {"type": "number", "min": 0.5, "max": 300},
    "limits.retries": {"type": "integer", "min": 0, "required": False},
    "features": {"type": "array", "required": False},
    "debug": {"type": "boolean", "required": False},
}

VALID_TOML = """\
debug = false
features = ["lint", "tests"]

[service]
name = "repo-ready"
port = 8080
visibility = "public repo"
review = "Graded"

[limits]
timeout_s = 30.5
retries = 3
"""

VALID_JSON = """\
{
  "service": {"name": "repo-ready", "port": 8080, "visibility": "private repo"},
  "limits": {"timeout_s": 30}
}
"""


def kinds(report):
    return [(finding.kind, finding.path) for finding in report.findings]


class TestValidConfigs(unittest.TestCase):
    def test_valid_toml_has_no_findings(self) -> None:
        report = validate_config_text(VALID_TOML, "toml", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.checked, len(SCHEMA))

    def test_valid_json_with_optional_keys_absent(self) -> None:
        report = validate_config_text(VALID_JSON, "json", SCHEMA)
        self.assertTrue(report.ok)

    def test_bounds_are_inclusive(self) -> None:
        for port in (1, 65535):
            config = {"service": {"name": "x", "port": port, "visibility": "public repo"}, "limits": {"timeout_s": 300}}
            self.assertTrue(validate_config(config, SCHEMA).ok, port)

    def test_integer_accepted_for_number_type(self) -> None:
        report = validate_config({"limit": 5}, {"limit": {"type": "number", "max": 10}})
        self.assertTrue(report.ok)

    def test_untyped_field_accepts_any_value(self) -> None:
        for value in ("text", 1, None, [1], {"a": 1}):
            self.assertTrue(validate_config({"extra": value}, {"extra": {}}).ok, value)

    def test_unknown_config_keys_are_ignored(self) -> None:
        self.assertTrue(validate_config({"a": 1, "b": 2}, {"a": {"type": "integer"}}).ok)


class TestRequiredKeys(unittest.TestCase):
    def test_missing_required_keys_reported(self) -> None:
        report = validate_config({"service": {"name": "x"}}, SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(
            kinds(report),
            [
                ("missing_key", "limits.timeout_s"),
                ("missing_key", "service.port"),
                ("missing_key", "service.visibility"),
            ],
        )
        self.assertEqual(report.findings[0].message, "required key limits.timeout_s is missing")

    def test_intermediate_non_table_counts_as_missing(self) -> None:
        report = validate_config({"service": "flat"}, {"service.name": {"type": "string"}})
        self.assertEqual(kinds(report), [("missing_key", "service.name")])

    def test_optional_missing_key_is_fine(self) -> None:
        self.assertTrue(validate_config({}, {"debug": {"type": "boolean", "required": False}}).ok)

    def test_explicit_null_is_present(self) -> None:
        report = validate_config({"name": None}, {"name": {"type": "string"}})
        self.assertEqual(kinds(report), [("type_mismatch", "name")])


class TestTypes(unittest.TestCase):
    def test_type_mismatch_skips_further_checks(self) -> None:
        report = validate_config({"port": "8080"}, {"port": {"type": "integer", "min": 1, "enum": [80, 443]}})
        self.assertEqual(kinds(report), [("type_mismatch", "port")])
        self.assertEqual(report.findings[0].message, "port must be of type integer, got str")

    def test_bool_is_not_a_number(self) -> None:
        for field_type in ("integer", "number"):
            report = validate_config({"n": True}, {"n": {"type": field_type}})
            self.assertEqual(kinds(report), [("type_mismatch", "n")], field_type)

    def test_float_is_not_an_integer(self) -> None:
        report = validate_config({"n": 1.0}, {"n": {"type": "integer"}})
        self.assertEqual(kinds(report), [("type_mismatch", "n")])

    def test_each_type_accepts_matching_value(self) -> None:
        samples = {
            "string": "s",
            "integer": 3,
            "number": 2.5,
            "boolean": False,
            "array": [1, 2],
            "table": {"k": "v"},
        }
        self.assertEqual(set(samples), set(TYPES))
        for field_type, value in samples.items():
            self.assertTrue(validate_config({"f": value}, {"f": {"type": field_type}}).ok, field_type)

    def test_table_rejects_array(self) -> None:
        report = validate_config({"f": [1]}, {"f": {"type": "table"}})
        self.assertEqual(kinds(report), [("type_mismatch", "f")])


class TestBounds(unittest.TestCase):
    def test_below_minimum(self) -> None:
        report = validate_config({"port": 0}, {"port": {"type": "integer", "min": 1, "max": 10}})
        self.assertEqual(kinds(report), [("below_minimum", "port")])
        self.assertEqual(report.findings[0].message, "port is 0, below the minimum 1")

    def test_above_maximum(self) -> None:
        report = validate_config({"port": 70000}, {"port": {"type": "integer", "max": 65535}})
        self.assertEqual(kinds(report), [("above_maximum", "port")])
        self.assertEqual(report.findings[0].message, "port is 70000, above the maximum 65535")

    def test_nan_fails_both_bounds(self) -> None:
        report = validate_config({"x": float("nan")}, {"x": {"type": "number", "min": 0, "max": 1}})
        self.assertEqual(kinds(report), [("below_minimum", "x"), ("above_maximum", "x")])

    def test_infinity_above_maximum(self) -> None:
        report = validate_config({"x": float("inf")}, {"x": {"type": "number", "max": 1e9}})
        self.assertEqual(kinds(report), [("above_maximum", "x")])

    def test_toml_special_floats(self) -> None:
        report = validate_config_text("x = -inf\n", "toml", {"x": {"type": "number", "min": -1}})
        self.assertEqual(kinds(report), [("below_minimum", "x")])


class TestEnums(unittest.TestCase):
    def test_value_outside_enum(self) -> None:
        config = {"service": {"name": "x", "port": 80, "visibility": "internal"}, "limits": {"timeout_s": 1}}
        report = validate_config(config, SCHEMA)
        self.assertEqual(kinds(report), [("not_in_enum", "service.visibility")])
        self.assertEqual(
            report.findings[0].message,
            "service.visibility is 'internal', expected one of 'public repo', 'private repo'",
        )

    def test_enum_comparison_is_type_strict(self) -> None:
        self.assertFalse(validate_config({"x": True}, {"x": {"enum": [1]}}).ok)
        self.assertFalse(validate_config({"x": 1.0}, {"x": {"enum": [1]}}).ok)
        self.assertTrue(validate_config({"x": 1}, {"x": {"enum": [1, 2]}}).ok)

    def test_enum_combined_with_bounds(self) -> None:
        schema = {"w": {"type": "integer", "max": 8, "enum": [1, 2, 4, 8]}}
        report = validate_config({"w": 16}, schema)
        self.assertEqual(kinds(report), [("above_maximum", "w"), ("not_in_enum", "w")])


class TestParsing(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(FORMATS, ("json", "toml"))

    def test_parse_toml_and_json(self) -> None:
        self.assertEqual(parse_config_text('a = 1\n[b]\nc = "d"\n', "toml"), {"a": 1, "b": {"c": "d"}})
        self.assertEqual(parse_config_text('{"a": [1, 2]}', "json"), {"a": [1, 2]})

    def test_invalid_toml_is_parse_error_finding(self) -> None:
        report = validate_config_text("port = \n", "toml", SCHEMA)
        self.assertEqual(kinds(report), [("parse_error", "")])
        self.assertTrue(report.findings[0].message.startswith("invalid TOML: "))
        self.assertFalse(report.ok)

    def test_invalid_json_is_parse_error_finding(self) -> None:
        report = validate_config_text("{not json", "json", SCHEMA)
        self.assertEqual(kinds(report), [("parse_error", "")])
        self.assertTrue(report.findings[0].message.startswith("invalid JSON: "))

    def test_json_top_level_must_be_object(self) -> None:
        report = validate_config_text("[1, 2]", "json", SCHEMA)
        self.assertEqual(report.findings[0].message, "invalid JSON: top level must be an object")

    def test_empty_text(self) -> None:
        self.assertEqual(parse_config_text("", "toml"), {})
        self.assertEqual(kinds(validate_config_text("", "json", SCHEMA)), [("parse_error", "")])

    def test_unknown_format_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown config format"):
            parse_config_text("a: 1", "yaml")
        with self.assertRaisesRegex(ValueError, "unknown config format"):
            validate_config_text("a: 1", "yaml", SCHEMA)

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_config_text(b"a = 1", "toml")  # type: ignore[arg-type]


class TestSchemaValidation(unittest.TestCase):
    def test_parse_schema_normalises_and_sorts(self) -> None:
        specs = parse_schema({"b": {"type": "integer", "min": 0}, "a": {"enum": ("x",), "required": False}})
        self.assertEqual(
            specs,
            (
                FieldSpec("a", None, False, None, None, ("x",)),
                FieldSpec("b", "integer", True, 0, None, None),
            ),
        )

    def test_type_errors(self) -> None:
        bad_schemas = [
            ["not", "a", "mapping"],
            {1: {}},
            {"a": "string"},
            {"a": {"required": "yes"}},
            {"a": {"type": "integer", "min": "1"}},
            {"a": {"type": "integer", "max": True}},
            {"a": {"enum": "abc"}},
        ]
        for schema in bad_schemas:
            with self.assertRaises(TypeError, msg=repr(schema)):
                parse_schema(schema)

    def test_value_errors(self) -> None:
        bad_schemas = [
            {"": {}},
            {"a..b": {}},
            {"a": {"type": "float"}},
            {"a": {"minimum": 1}},
            {"a": {"type": "string", "min": 1}},
            {"a": {"min": 1}},
            {"a": {"type": "integer", "min": 5, "max": 1}},
            {"a": {"type": "number", "min": float("nan")}},
            {"a": {"enum": []}},
        ]
        for schema in bad_schemas:
            with self.assertRaises(ValueError, msg=repr(schema)):
                parse_schema(schema)

    def test_bad_schema_raises_even_for_unparseable_text(self) -> None:
        with self.assertRaises(ValueError):
            validate_config_text("{", "json", {"a": {"type": "float"}})

    def test_config_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            validate_config(["a"], SCHEMA)  # type: ignore[arg-type]


class TestReport(unittest.TestCase):
    def test_findings_sorted_by_path_then_kind(self) -> None:
        schema = {
            "z": {"type": "integer"},
            "a": {"type": "integer", "min": 5, "enum": [5, 6]},
            "m": {"type": "string"},
        }
        report = validate_config({"a": 1, "m": 3}, schema)
        self.assertEqual(
            kinds(report),
            [("below_minimum", "a"), ("not_in_enum", "a"), ("type_mismatch", "m"), ("missing_key", "z")],
        )

    def test_deterministic_across_runs(self) -> None:
        reports = {validate_config_text('{"service": {"port": -1}}', "json", SCHEMA) for _ in range(3)}
        self.assertEqual(len(reports), 1)

    def test_kinds_listed(self) -> None:
        self.assertEqual(
            KINDS,
            ("parse_error", "missing_key", "type_mismatch", "below_minimum", "above_maximum", "not_in_enum"),
        )

    def test_finding_is_frozen(self) -> None:
        finding = ConfigFinding("missing_key", "a", "required key a is missing")
        with self.assertRaises(FrozenInstanceError):
            finding.path = "b"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
