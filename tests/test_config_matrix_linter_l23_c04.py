import unittest

from repo_ready.config_linter_l23_c04 import (
    DEBUG_PRODUCTION,
    MISSING_REQUIRED,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    lint_resolved,
)
from repo_ready.config_resolver_l23_c04 import (
    ConfigResolutionError,
    FieldSchema,
    deep_merge,
    interpolate,
    resolve_environment,
    validate_schema,
)

ENVS = {
    "base": {"db": {"host": "localhost", "port": 5432}, "debug": False},
    "staging": {"extends": "base", "db": {"host": "stg.internal"}},
    "production": {"extends": "base", "db": {"port": 6432}, "debug": True},
}


class TestDeepMerge(unittest.TestCase):
    def test_nested_mappings_merge_and_upper_wins(self) -> None:
        merged = deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3}, "b": {"z": 4}})
        self.assertEqual(merged, {"a": {"x": 1, "y": 3}, "b": {"z": 4}})

    def test_inputs_are_not_mutated(self) -> None:
        base = {"a": {"x": 1}}
        deep_merge(base, {"a": {"x": 2}})
        self.assertEqual(base, {"a": {"x": 1}})


class TestResolve(unittest.TestCase):
    def test_chain_and_values_for_staging(self) -> None:
        resolved = resolve_environment(ENVS, "staging")
        self.assertEqual(resolved.chain, ("base", "staging"))
        self.assertEqual(
            resolved.values, {"db": {"host": "stg.internal", "port": 5432}, "debug": False}
        )

    def test_provenance_records_setting_layer(self) -> None:
        resolved = resolve_environment(ENVS, "staging")
        self.assertEqual(
            resolved.provenance,
            {"db.host": "staging", "db.port": "base", "debug": "base"},
        )

    def test_override_layer_wins_and_is_provenance_tagged(self) -> None:
        resolved = resolve_environment(ENVS, "production", override={"debug": False})
        self.assertEqual(resolved.values["debug"], False)
        self.assertEqual(resolved.provenance["debug"], "override")
        self.assertEqual(resolved.chain, ("base", "production", "override"))

    def test_multi_level_extends(self) -> None:
        envs = {
            "base": {"level": 0, "a": 0},
            "mid": {"extends": "base", "level": 1},
            "leaf": {"extends": "mid", "level": 2},
        }
        resolved = resolve_environment(envs, "leaf")
        self.assertEqual(resolved.chain, ("base", "mid", "leaf"))
        self.assertEqual(resolved.values, {"level": 2, "a": 0})
        self.assertEqual(resolved.provenance, {"a": "base", "level": "leaf"})

    def test_cycle_is_detected(self) -> None:
        envs = {"a": {"extends": "b"}, "b": {"extends": "a"}}
        with self.assertRaisesRegex(ConfigResolutionError, "cycle detected: a -> b -> a"):
            resolve_environment(envs, "a")

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "cycle"):
            resolve_environment({"a": {"extends": "a"}}, "a")

    def test_unknown_environment_and_parent(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "unknown environment 'nope'"):
            resolve_environment(ENVS, "nope")
        with self.assertRaisesRegex(ConfigResolutionError, "unknown environment 'ghost'"):
            resolve_environment({"a": {"extends": "ghost"}}, "a")

    def test_bad_extends_and_name(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_environment({"a": {"extends": ""}}, "a")
        with self.assertRaises(ConfigResolutionError):
            resolve_environment({"a": {"extends": 3}}, "a")
        with self.assertRaises(ConfigResolutionError):
            resolve_environment(ENVS, "")


class TestInterpolate(unittest.TestCase):
    def test_substitutes_nested_strings(self) -> None:
        value = interpolate(
            {"url": "postgres://${USER}@${HOST}/db", "n": 1, "items": ["${HOST}"]},
            {"USER": "app", "HOST": "h1"},
        )
        self.assertEqual(value, {"url": "postgres://app@h1/db", "n": 1, "items": ["h1"]})

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, r"unresolved variable \$\{MISSING\}"):
            interpolate({"a": "${MISSING}"}, {})

    def test_text_without_references_is_unchanged(self) -> None:
        self.assertEqual(interpolate("$HOME {x}", {}), "$HOME {x}")


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "name": FieldSchema("str", required=True),
        "workers": FieldSchema("int"),
        "ratio": FieldSchema("float"),
        "debug": FieldSchema("bool"),
        "tier": FieldSchema("enum", choices=("gold", "silver")),
        "port": FieldSchema("range", minimum=1, maximum=65535),
    }

    def test_valid_values_have_no_errors(self) -> None:
        values = {"name": "x", "workers": 4, "ratio": 0.5, "debug": True, "tier": "gold", "port": 80}
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_type_and_range_errors_are_sorted(self) -> None:
        values = {"name": 5, "workers": True, "debug": 1, "tier": "bronze", "port": 70000}
        self.assertEqual(
            validate_schema(values, self.SCHEMA),
            [
                "debug: expected bool, got int",
                "name: expected str, got int",
                "port: 70000 outside range [1, 65535]",
                "tier: must be one of ['gold', 'silver'], got 'bronze'",
                "workers: expected int, got bool",
            ],
        )

    def test_missing_required_key(self) -> None:
        self.assertEqual(
            validate_schema({}, self.SCHEMA), ["name: required key is missing"]
        )

    def test_range_boundaries_are_inclusive(self) -> None:
        self.assertEqual(validate_schema({"name": "x", "port": 1}, self.SCHEMA), [])
        self.assertEqual(validate_schema({"name": "x", "port": 65535}, self.SCHEMA), [])

    def test_invalid_schema_definitions_raise(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            FieldSchema("decimal")
        with self.assertRaises(ConfigResolutionError):
            FieldSchema("enum")
        with self.assertRaises(ConfigResolutionError):
            FieldSchema("range", minimum=5, maximum=1)


class TestLinter(unittest.TestCase):
    def rules(self, findings) -> list[tuple[str, str, str]]:
        return [(f.rule, f.path, f.layer) for f in findings]

    def test_secret_plaintext_flagged_but_variable_reference_is_not(self) -> None:
        resolved = resolve_environment(
            {"base": {"api_key": "abc123", "db": {"password": "${DB_PASS}"}}}, "base"
        )
        findings = lint_resolved(resolved)
        self.assertEqual(self.rules(findings), [(SECRET_PLAINTEXT, "api_key", "base")])
        self.assertEqual(findings[0].severity, "FAIL")

    def test_debug_in_production_flagged_with_layer(self) -> None:
        resolved = resolve_environment(ENVS, "production")
        findings = lint_resolved(resolved)
        self.assertEqual(self.rules(findings), [(DEBUG_PRODUCTION, "debug", "production")])

    def test_debug_in_staging_is_not_flagged(self) -> None:
        resolved = resolve_environment(ENVS, "staging")
        self.assertEqual(lint_resolved(resolved), ())

    def test_missing_required_schema_key(self) -> None:
        resolved = resolve_environment({"base": {"a": 1}}, "base")
        schema = {"b.c": FieldSchema("int", required=True)}
        findings = lint_resolved(resolved, schema=schema)
        self.assertEqual(self.rules(findings), [(MISSING_REQUIRED, "b.c", "none")])

    def test_unused_override_key(self) -> None:
        envs = {"base": {"a": 1}}
        resolved = resolve_environment(envs, "base", override={"a": 2, "stray": 3})
        findings = lint_resolved(
            resolved, override={"a": 2, "stray": 3}, environment_layers=envs
        )
        self.assertEqual(self.rules(findings), [(UNUSED_OVERRIDE, "stray", "override")])
        self.assertEqual(findings[0].severity, "WARN")

    def test_findings_are_sorted_by_path(self) -> None:
        envs = {"production": {"zz_token": "plain", "aa_password": "pw", "debug": True}}
        findings = lint_resolved(resolve_environment(envs, "production"))
        self.assertEqual([f.path for f in findings], ["aa_password", "debug", "zz_token"])


if __name__ == "__main__":
    unittest.main()
