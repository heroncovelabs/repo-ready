import dataclasses
import unittest

from repo_ready.config_default_drift_checker import (
    MISSING_FROM_TEMPLATE,
    TYPE_MISMATCH,
    UNKNOWN_IN_TEMPLATE,
    VALUE_MISMATCH,
    DefaultDrift,
    DriftReport,
    check_default_drift,
    check_template_text,
    defaults_from_dataclass,
    detect_format,
    flatten_config,
    parse_template,
    render_markdown,
    render_report,
)

CODE_DEFAULTS = {
    "repo": {"visibility": "public repo", "graded": True},
    "server": {"host": "127.0.0.1", "port": 8080, "timeout": 30.0},
    "tags": ["ci", "lint"],
}

JSON_TEMPLATE = """
{
  "repo": {"visibility": "public repo", "graded": true},
  "server": {"host": "127.0.0.1", "port": 8080, "timeout": 30},
  "tags": ["ci", "lint"]
}
"""

TOML_TEMPLATE = """
tags = ["ci", "lint"]

[repo]
visibility = "public repo"
graded = true

[server]
host = "127.0.0.1"
port = 8080
timeout = 30.0
"""


@dataclasses.dataclass
class _Server:
    host: str = "127.0.0.1"
    port: int = 8080


@dataclasses.dataclass
class _Settings:
    name: str
    visibility: str = "private repo"
    retries: int = 3
    tags: list[str] = dataclasses.field(default_factory=lambda: ["ci"])
    server: _Server = dataclasses.field(default_factory=_Server)


class TestDefaultDrift(unittest.TestCase):
    def test_is_frozen(self) -> None:
        drift = DefaultDrift("a", VALUE_MISMATCH, 1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            drift.key = "b"  # type: ignore[misc]

    def test_rejects_bad_key_or_kind(self) -> None:
        with self.assertRaises(TypeError):
            DefaultDrift(1, VALUE_MISMATCH)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DefaultDrift("", VALUE_MISMATCH)
        with self.assertRaises(ValueError):
            DefaultDrift("a", "bogus")  # type: ignore[arg-type]


class TestDetectFormat(unittest.TestCase):
    def test_known_suffixes(self) -> None:
        self.assertEqual(detect_format("config.example.json"), "json")
        self.assertEqual(detect_format("Settings.Example.TOML"), "toml")

    def test_rejects_unknown_suffix_and_non_string(self) -> None:
        with self.assertRaises(ValueError):
            detect_format("config.yaml")
        with self.assertRaises(TypeError):
            detect_format(None)  # type: ignore[arg-type]


class TestParseTemplate(unittest.TestCase):
    def test_parses_json_and_toml(self) -> None:
        self.assertEqual(parse_template('{"a": 1}', "json"), {"a": 1})
        self.assertEqual(parse_template("a = 1\n", "toml"), {"a": 1})

    def test_rejects_malformed_documents(self) -> None:
        with self.assertRaises(ValueError):
            parse_template("{not json", "json")
        with self.assertRaises(ValueError):
            parse_template("a = = 1", "toml")

    def test_rejects_non_object_json(self) -> None:
        with self.assertRaises(ValueError):
            parse_template("[1, 2]", "json")

    def test_rejects_non_standard_json_constants(self) -> None:
        with self.assertRaises(ValueError):
            parse_template('{"a": NaN}', "json")

    def test_rejects_unknown_format_and_non_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_template("a: 1", "yaml")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_template(b"{}", "json")  # type: ignore[arg-type]


class TestFlattenConfig(unittest.TestCase):
    def test_flattens_nested_tables(self) -> None:
        self.assertEqual(
            flatten_config({"db": {"host": "x", "pool": {"size": 5}}, "debug": False}),
            {"db.host": "x", "db.pool.size": 5, "debug": False},
        )

    def test_keeps_lists_and_empty_tables_as_leaves(self) -> None:
        self.assertEqual(
            flatten_config({"tags": [{"a": 1}], "extra": {}}),
            {"tags": [{"a": 1}], "extra": {}},
        )

    def test_accepts_pre_flattened_keys(self) -> None:
        self.assertEqual(flatten_config({"db.port": 1}), {"db.port": 1})

    def test_rejects_colliding_paths(self) -> None:
        with self.assertRaises(ValueError):
            flatten_config({"db.port": 1, "db": {"port": 2}})

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            flatten_config([("a", 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            flatten_config({1: "a"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            flatten_config({"": 1})


class TestDefaultsFromDataclass(unittest.TestCase):
    def test_collects_defaults_and_factories(self) -> None:
        self.assertEqual(
            defaults_from_dataclass(_Settings),
            {
                "visibility": "private repo",
                "retries": 3,
                "tags": ["ci"],
                "server.host": "127.0.0.1",
                "server.port": 8080,
            },
        )

    def test_rejects_non_dataclass_and_instances(self) -> None:
        with self.assertRaises(TypeError):
            defaults_from_dataclass(dict)
        with self.assertRaises(TypeError):
            defaults_from_dataclass(_Server())  # type: ignore[arg-type]


class TestCheckDefaultDrift(unittest.TestCase):
    def test_matching_templates_are_clean(self) -> None:
        for text, name in ((JSON_TEMPLATE, "config.json"), (TOML_TEMPLATE, "config.toml")):
            with self.subTest(name=name):
                report = check_template_text(CODE_DEFAULTS, text, name)
                self.assertTrue(report.is_clean)
                self.assertEqual(report.template_name, name)

    def test_classifies_every_kind(self) -> None:
        template = {
            "repo": {"visibility": "private repo", "graded": "yes"},
            "server": {"host": "127.0.0.1", "port": 8080},
            "tags": ["ci", "lint"],
            "legacy": 1,
        }
        report = check_default_drift(CODE_DEFAULTS, template)
        self.assertEqual(
            report.drifts,
            (
                DefaultDrift("legacy", UNKNOWN_IN_TEMPLATE, None, 1),
                DefaultDrift("repo.graded", TYPE_MISMATCH, True, "yes"),
                DefaultDrift("repo.visibility", VALUE_MISMATCH, "public repo", "private repo"),
                DefaultDrift("server.timeout", MISSING_FROM_TEMPLATE, 30.0, None),
            ),
        )
        self.assertFalse(report.is_clean)
        self.assertEqual(len(report.by_kind(TYPE_MISMATCH)), 1)

    def test_boolean_is_not_a_number(self) -> None:
        report = check_default_drift({"a": True, "b": 0}, {"a": 1, "b": False})
        self.assertEqual([drift.kind for drift in report.drifts], [TYPE_MISMATCH] * 2)

    def test_int_and_float_compare_by_value(self) -> None:
        self.assertTrue(check_default_drift({"a": 8}, {"a": 8.0}).is_clean)
        report = check_default_drift({"a": 8}, {"a": 8.5})
        self.assertEqual(report.drifts[0].kind, VALUE_MISMATCH)

    def test_nan_matches_nan(self) -> None:
        self.assertTrue(check_default_drift({"a": float("nan")}, {"a": float("nan")}).is_clean)

    def test_list_order_and_element_types_matter(self) -> None:
        self.assertTrue(check_default_drift({"a": ("x", 1)}, {"a": ["x", 1.0]}).is_clean)
        self.assertEqual(
            check_default_drift({"a": [1, 2]}, {"a": [2, 1]}).drifts[0].kind, VALUE_MISMATCH
        )
        self.assertEqual(
            check_default_drift({"a": [1]}, {"a": [True]}).drifts[0].kind, VALUE_MISMATCH
        )

    def test_table_and_scalar_conflict_is_reported_per_key(self) -> None:
        report = check_default_drift({"db": "sqlite"}, {"db": {"url": "x"}})
        self.assertEqual(
            [(drift.key, drift.kind) for drift in report.drifts],
            [("db", MISSING_FROM_TEMPLATE), ("db.url", UNKNOWN_IN_TEMPLATE)],
        )

    def test_none_default_is_compared_as_null(self) -> None:
        report = check_default_drift({"a": None}, {"a": ""})
        self.assertEqual(report.drifts, (DefaultDrift("a", TYPE_MISMATCH, None, ""),))

    def test_result_is_deterministic(self) -> None:
        first = check_default_drift({"b": 1, "a": 2}, {"c": 3})
        second = check_default_drift({"a": 2, "b": 1}, {"c": 3})
        self.assertEqual(first, second)
        self.assertEqual([drift.key for drift in first.drifts], ["a", "b", "c"])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_default_drift("a=1", {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_default_drift({}, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_default_drift({}, {}, template_name="")
        with self.assertRaises(ValueError):
            DriftReport("t", ()).by_kind("bogus")  # type: ignore[arg-type]

    def test_template_text_errors_propagate(self) -> None:
        with self.assertRaises(ValueError):
            check_template_text({}, "{}", "config.ini")
        with self.assertRaises(ValueError):
            check_template_text({}, "{", "config.json")

    def test_dataclass_defaults_against_toml(self) -> None:
        text = 'visibility = "private repo"\nretries = 5\ntags = ["ci"]\n[server]\nhost = "127.0.0.1"\nport = 8080\n'
        report = check_template_text(defaults_from_dataclass(_Settings), text, "app.toml")
        self.assertEqual(report.drifts, (DefaultDrift("retries", VALUE_MISMATCH, 3, 5),))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = check_default_drift(
            {"mode": "public repo", "port": 80, "opts": {"b": 1, "a": 2}},
            {"mode": "private repo", "extra": [1, "x|y"]},
            template_name="config.json",
        )

    def test_render_report_lines(self) -> None:
        self.assertEqual(
            render_report(self.report),
            'unknown_in_template extra: code=<absent> template=[1,"x|y"]\n'
            'value_mismatch mode: code="public repo" template="private repo"\n'
            "missing_from_template opts.a: code=2 template=<absent>\n"
            "missing_from_template opts.b: code=1 template=<absent>\n"
            "missing_from_template port: code=80 template=<absent>\n",
        )

    def test_render_report_clean(self) -> None:
        clean = check_default_drift({"a": 1}, {"a": 1}, template_name="x.toml")
        self.assertEqual(render_report(clean), "OK x.toml: matches code defaults\n")

    def test_render_markdown_table_and_signature(self) -> None:
        text = render_markdown(self.report)
        self.assertTrue(text.startswith("## Config default drift: `config.json`\n"))
        self.assertIn("Found 5 drift record(s).", text)
        self.assertIn('| unknown_in_template | `extra` | `<absent>` | `[1,"x\\|y"]` |', text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_render_markdown_clean(self) -> None:
        text = render_markdown(DriftReport("x.json", ()))
        self.assertIn("The template matches every code default.", text)
        self.assertNotIn("| Kind |", text)

    def test_renderers_reject_non_reports(self) -> None:
        with self.assertRaises(TypeError):
            render_report([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_markdown({})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
