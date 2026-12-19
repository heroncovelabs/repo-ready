import dataclasses
import unittest

from repo_ready.config_drift_auditor import (
    CHANGED,
    MISSING,
    UNEXPECTED,
    ConfigDrift,
    audit_config_drift,
    normalize_value,
    render_report,
)


class TestConfigDrift(unittest.TestCase):
    def test_is_frozen(self) -> None:
        drift = ConfigDrift("a", CHANGED, 1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            drift.key = "b"  # type: ignore[misc]

    def test_kinds_are_exposed(self) -> None:
        self.assertEqual((MISSING, UNEXPECTED, CHANGED), ("missing", "unexpected", "changed"))

    def test_absent_sides_default_to_none(self) -> None:
        missing = ConfigDrift("a", MISSING, expected=1)
        unexpected = ConfigDrift("b", UNEXPECTED, observed=2)
        self.assertIsNone(missing.observed)
        self.assertIsNone(unexpected.expected)

    def test_rejects_bad_key_or_kind(self) -> None:
        with self.assertRaises(TypeError):
            ConfigDrift(1, MISSING)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConfigDrift("a", "bogus")  # type: ignore[arg-type]

    def test_values_are_not_normalized(self) -> None:
        drift = ConfigDrift("a", CHANGED, {"b": 1, "a": 2}, [3, 1])
        self.assertEqual(drift.expected, {"b": 1, "a": 2})
        self.assertEqual(drift.observed, [3, 1])


class TestNormalizeValue(unittest.TestCase):
    def test_mapping_key_order_is_ignored(self) -> None:
        self.assertEqual(
            normalize_value({"b": 1, "a": 2}),
            normalize_value({"a": 2, "b": 1}),
        )

    def test_nested_mapping_key_order_is_ignored(self) -> None:
        left = {"db": {"port": 5432, "host": "localhost"}, "list": [{"y": 1, "x": 2}]}
        right = {"list": [{"x": 2, "y": 1}], "db": {"host": "localhost", "port": 5432}}
        self.assertEqual(normalize_value(left), normalize_value(right))

    def test_list_order_changes_normalization(self) -> None:
        self.assertNotEqual(normalize_value([1, 2]), normalize_value([2, 1]))

    def test_bool_is_distinct_from_number(self) -> None:
        self.assertNotEqual(normalize_value(True), normalize_value(1))
        self.assertNotEqual(normalize_value(False), normalize_value(0))

    def test_none_and_string_are_distinct(self) -> None:
        self.assertNotEqual(normalize_value(None), normalize_value("None"))
        self.assertNotEqual(normalize_value("1"), normalize_value(1))

    def test_unicode_is_preserved_verbatim(self) -> None:
        self.assertEqual(normalize_value("café"), 'json:"café"')

    def test_non_json_values_use_tagged_repr(self) -> None:
        class Custom:
            def __repr__(self) -> str:
                return "custom"

        normalized = normalize_value(Custom())
        self.assertEqual(normalized, "repr:Custom:custom")
        self.assertNotEqual(normalized, normalize_value("custom"))

    def test_non_string_mapping_key_is_canonicalized_not_raised(self) -> None:
        self.assertEqual(normalize_value({1: "a"}), 'json:{"1":"a"}')

    def test_values_json_cannot_encode_fall_back_to_typed_repr(self) -> None:
        self.assertEqual(normalize_value({1, 2}), "repr:set:{1, 2}")
        self.assertEqual(normalize_value(b"raw"), "repr:bytes:b'raw'")
        self.assertNotEqual(normalize_value(b"raw"), normalize_value("raw"))

    def test_non_finite_floats_fall_back_and_stay_distinct(self) -> None:
        self.assertTrue(normalize_value(float("nan")).startswith("repr:float:"))
        self.assertNotEqual(
            normalize_value(float("nan")), normalize_value(float("inf"))
        )


class TestAuditConfigDrift(unittest.TestCase):
    def test_identical_mappings_have_no_drift(self) -> None:
        config = {"a": 1, "b": "x", "nested": {"k": [1, 2]}}
        self.assertEqual(audit_config_drift(config, dict(config)), [])

    def test_empty_mappings_have_no_drift(self) -> None:
        self.assertEqual(audit_config_drift({}, {}), [])

    def test_classifies_missing_unexpected_and_changed(self) -> None:
        expected = {"alpha": 1, "beta": "old", "gamma": {"a": 1}, "same": True}
        observed = {"beta": "new", "gamma": {"a": 2}, "same": True, "zeta": 9, "eta": None}
        self.assertEqual(
            audit_config_drift(expected, observed),
            [
                ConfigDrift("alpha", MISSING, 1, None),
                ConfigDrift("beta", CHANGED, "old", "new"),
                ConfigDrift("eta", UNEXPECTED, None, None),
                ConfigDrift("gamma", CHANGED, {"a": 1}, {"a": 2}),
                ConfigDrift("zeta", UNEXPECTED, None, 9),
            ],
        )
        self.assertEqual(
            [drift.key for drift in audit_config_drift(expected, observed)],
            ["alpha", "beta", "eta", "gamma", "zeta"],
        )

    def test_results_are_sorted_by_key_regardless_of_input_order(self) -> None:
        expected = {"z": 1, "a": 1, "m": 1}
        observed = {"m": 2, "a": 1, "z": 0}
        drifts = audit_config_drift(expected, observed)
        self.assertEqual([d.key for d in drifts], ["m", "z"])
        self.assertEqual(
            audit_config_drift(dict(reversed(list(expected.items()))), dict(reversed(list(observed.items())))),
            drifts,
        )

    def test_nested_mapping_key_order_is_not_drift(self) -> None:
        expected = {"db": {"host": "localhost", "port": 5432}}
        observed = {"db": {"port": 5432, "host": "localhost"}}
        self.assertEqual(audit_config_drift(expected, observed), [])

    def test_list_order_is_drift(self) -> None:
        drifts = audit_config_drift({"allowed": ["a", "b"]}, {"allowed": ["b", "a"]})
        self.assertEqual(drifts, [ConfigDrift("allowed", CHANGED, ["a", "b"], ["b", "a"])])

    def test_bool_and_int_are_not_interchangeable(self) -> None:
        self.assertEqual(
            audit_config_drift({"debug": True}, {"debug": 1}),
            [ConfigDrift("debug", CHANGED, True, 1)],
        )
        self.assertEqual(
            audit_config_drift({"level": 0}, {"level": False}),
            [ConfigDrift("level", CHANGED, 0, False)],
        )

    def test_present_none_is_not_missing(self) -> None:
        self.assertEqual(audit_config_drift({"a": None}, {"a": None}), [])
        self.assertEqual(
            audit_config_drift({"a": None}, {}),
            [ConfigDrift("a", MISSING, None, None)],
        )
        self.assertEqual(
            audit_config_drift({}, {"a": None}),
            [ConfigDrift("a", UNEXPECTED, None, None)],
        )

    def test_present_side_with_none_is_classified_by_kind(self) -> None:
        missing, = audit_config_drift({"a": None}, {})
        self.assertEqual(missing.kind, MISSING)
        unexpected, = audit_config_drift({}, {"a": None})
        self.assertEqual(unexpected.kind, UNEXPECTED)

    def test_changed_to_none_is_reported(self) -> None:
        self.assertEqual(
            audit_config_drift({"a": 1}, {"a": None}),
            [ConfigDrift("a", CHANGED, 1, None)],
        )

    def test_all_drift_kinds_in_one_audit(self) -> None:
        expected = {"missing": 1, "changed": "x", "same": 2}
        observed = {"changed": "y", "same": 2, "unexpected": 3}
        self.assertEqual(
            audit_config_drift(expected, observed),
            [
                ConfigDrift("changed", CHANGED, "x", "y"),
                ConfigDrift("missing", MISSING, 1, None),
                ConfigDrift("unexpected", UNEXPECTED, None, 3),
            ],
        )

    def test_accepts_mapping_subclass(self) -> None:
        from collections import OrderedDict

        expected = OrderedDict([("b", 1), ("a", 2)])
        observed = OrderedDict([("a", 2), ("b", 3)])
        self.assertEqual(
            audit_config_drift(expected, observed),
            [ConfigDrift("b", CHANGED, 1, 3)],
        )

    def test_non_mapping_inputs_raise_type_error(self) -> None:
        for bad in ([("a", 1)], "a=1", None, 42):
            with self.assertRaises(TypeError):
                audit_config_drift(bad, {})  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                audit_config_drift({}, bad)  # type: ignore[arg-type]

    def test_non_string_keys_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            audit_config_drift({1: "a"}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            audit_config_drift({}, {1: "a"})  # type: ignore[dict-item]

    def test_unicode_keys_and_values(self) -> None:
        self.assertEqual(
            audit_config_drift({"naïve": "café"}, {"naïve": "thé"}),
            [ConfigDrift("naïve", CHANGED, "café", "thé")],
        )

    def test_values_are_stored_verbatim(self) -> None:
        before = {"b": 1, "a": 2}
        after = {"b": 2, "a": 2}
        drifts = audit_config_drift({"cfg": before}, {"cfg": after})
        self.assertEqual(drifts, [ConfigDrift("cfg", CHANGED, {"b": 1, "a": 2}, {"b": 2, "a": 2})])
        self.assertEqual(list(drifts[0].expected), ["b", "a"])

    def test_results_are_deterministic_across_runs(self) -> None:
        expected = {"b": 1, "a": {"x": 1, "y": 2}}
        observed = {"a": {"y": 3, "x": 1}, "c": 4}
        first = audit_config_drift(expected, observed)
        for _ in range(5):
            self.assertEqual(audit_config_drift(expected, observed), first)


class TestRenderReport(unittest.TestCase):
    def test_empty_report_is_empty_string(self) -> None:
        self.assertEqual(render_report([]), "")
        self.assertEqual(render_report(()), "")

    def test_renders_each_kind_as_plain_text(self) -> None:
        drifts = [
            ConfigDrift("alpha", MISSING, 1, None),
            ConfigDrift("beta", CHANGED, "old", "new"),
            ConfigDrift("gamma", UNEXPECTED, None, {"a": 1, "b": [2, 3]}),
        ]
        self.assertEqual(
            render_report(drifts),
            "missing alpha: expected=json:1 observed=json:null\n"
            'changed beta: expected=json:"old" observed=json:"new"\n'
            'unexpected gamma: expected=json:null observed=json:{"a":1,"b":[2,3]}\n',
        )

    def test_report_is_sorted_regardless_of_input_order(self) -> None:
        drifts = [
            ConfigDrift("z", CHANGED, 1, 2),
            ConfigDrift("a", UNEXPECTED, None, 3),
            ConfigDrift("m", MISSING, 4, None),
        ]
        expected = (
            "unexpected a: expected=json:null observed=json:3\n"
            "missing m: expected=json:4 observed=json:null\n"
            "changed z: expected=json:1 observed=json:2\n"
        )
        self.assertEqual(render_report(drifts), expected)
        self.assertEqual(render_report(tuple(reversed(drifts))), expected)

    def test_report_matches_audit_output(self) -> None:
        expected = {"a": 1, "b": 2}
        observed = {"b": 3, "c": 4}
        self.assertEqual(
            render_report(audit_config_drift(expected, observed)),
            "missing a: expected=json:1 observed=json:null\n"
            "changed b: expected=json:2 observed=json:3\n"
            "unexpected c: expected=json:null observed=json:4\n",
        )

    def test_report_ends_with_newline_and_has_one_line_per_drift(self) -> None:
        text = render_report([ConfigDrift("a", MISSING, 1), ConfigDrift("b", UNEXPECTED, observed=2)])
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(len(text.splitlines()), 2)

    def test_rejects_non_drift_entries(self) -> None:
        with self.assertRaises(TypeError):
            render_report(["not a drift"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_report("changed a: expected=1 observed=2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report(None)  # type: ignore[arg-type]

    def test_report_is_deterministic(self) -> None:
        drifts = [ConfigDrift("b", CHANGED, [1, 2], [2, 1]), ConfigDrift("a", MISSING, 1)]
        self.assertEqual(render_report(drifts), render_report(list(reversed(drifts))))


class TestStdlibOnly(unittest.TestCase):
    def test_module_imports_only_stdlib(self) -> None:
        import ast

        from pathlib import Path

        source = Path(__file__).resolve().parents[1] / "src" / "repo_ready" / "config_drift_auditor.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported)
        self.assertTrue(imported <= {"__future__", "json", "collections", "dataclasses", "typing"})


if __name__ == "__main__":
    unittest.main()
