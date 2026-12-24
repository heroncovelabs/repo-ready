import unittest

from repo_ready.config_linter_l23_b04 import (
    DEBUG_RULE,
    ERROR,
    REQUIRED_RULE,
    SECRET_RULE,
    UNUSED_RULE,
    WARNING,
    lint_config,
)
from repo_ready.config_resolver_l23_b04 import (
    ConfigCycleError,
    ConfigInterpolationError,
    ConfigResolveError,
    ConfigValidationError,
    ResolvedConfig,
    deep_merge,
    interpolate,
    resolve_layer,
    validate_schema,
)

LAYERS = {
    "base": {"db": {"host": "localhost", "port": 5432}, "debug": False, "tags": ["a", "b"]},
    "production": {"extends": "base", "db": {"host": "db.prod"}, "debug": True},
    "override": {"extends": ["production"], "db": {"port": 6543}, "tags": ["z"]},
}


class TestDeepMerge(unittest.TestCase):
    def test_nested_merge_and_list_replacement(self) -> None:
        merged = deep_merge({"a": {"x": 1, "y": 2}, "l": [1, 2]}, {"a": {"y": 3}, "l": [9]})
        self.assertEqual(merged, {"a": {"x": 1, "y": 3}, "l": [9]})

    def test_inputs_not_mutated(self) -> None:
        base = {"a": {"x": 1}}
        deep_merge(base, {"a": {"y": 2}})
        self.assertEqual(base, {"a": {"x": 1}})


class TestResolveLayer(unittest.TestCase):
    def test_inheritance_chain_values(self) -> None:
        resolved = resolve_layer(LAYERS, "override")
        self.assertEqual(
            resolved.values,
            {"db": {"host": "db.prod", "port": 6543}, "debug": True, "tags": ["z"]},
        )

    def test_provenance_tracks_owning_layer(self) -> None:
        resolved = resolve_layer(LAYERS, "override")
        self.assertEqual(
            resolved.provenance,
            {
                "db.host": "production",
                "db.port": "override",
                "debug": "production",
                "tags": "override",
            },
        )

    def test_base_only_provenance(self) -> None:
        resolved = resolve_layer(LAYERS, "base")
        self.assertEqual(resolved.values["db"]["port"], 5432)
        self.assertEqual(set(resolved.provenance.values()), {"base"})

    def test_extends_string_and_list_equivalent(self) -> None:
        layers = {"a": {"k": 1}, "b": {"extends": "a"}, "c": {"extends": ["a"]}}
        self.assertEqual(resolve_layer(layers, "b").values, resolve_layer(layers, "c").values)

    def test_cycle_detected(self) -> None:
        layers = {"a": {"extends": "b"}, "b": {"extends": "a"}}
        with self.assertRaises(ConfigCycleError) as ctx:
            resolve_layer(layers, "a")
        self.assertEqual(str(ctx.exception), "inheritance cycle: a -> b -> a")

    def test_self_cycle_detected(self) -> None:
        with self.assertRaises(ConfigCycleError):
            resolve_layer({"a": {"extends": "a"}}, "a")

    def test_unknown_layer_names(self) -> None:
        with self.assertRaises(ConfigResolveError):
            resolve_layer(LAYERS, "missing")
        with self.assertRaises(ConfigResolveError):
            resolve_layer({"a": {"extends": "nope"}}, "a")

    def test_malformed_extends(self) -> None:
        for bad in (3, [""], [1]):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigResolveError):
                    resolve_layer({"a": {"extends": bad}}, "a")

    def test_non_mapping_layer(self) -> None:
        with self.assertRaises(ConfigResolveError):
            resolve_layer({"a": "text"}, "a")
        with self.assertRaises(ConfigResolveError):
            resolve_layer([], "a")


class TestInterpolate(unittest.TestCase):
    def test_substitutes_nested_values(self) -> None:
        result = interpolate(
            {"url": "postgres://${USER}@${HOST}/db", "n": 3, "l": ["${HOST}"]},
            {"USER": "app", "HOST": "h1"},
        )
        self.assertEqual(result, {"url": "postgres://app@h1/db", "n": 3, "l": ["h1"]})

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaises(ConfigInterpolationError) as ctx:
            interpolate({"db": {"url": "${DB_URL}"}}, {})
        self.assertEqual(str(ctx.exception), "unresolved variable(s) DB_URL at db.url")

    def test_multiple_missing_sorted(self) -> None:
        with self.assertRaises(ConfigInterpolationError) as ctx:
            interpolate("${Z}-${A}-${A}", {})
        self.assertIn("A, Z", str(ctx.exception))

    def test_plain_text_untouched(self) -> None:
        self.assertEqual(interpolate("$HOME {x}", {}), "$HOME {x}")


class TestValidateSchema(unittest.TestCase):
    SCHEMA = {
        "name": {"type": "str", "required": True},
        "port": {"type": "int"},
        "ratio": {"type": "float", "min": 0, "max": 1},
        "debug": {"type": "bool"},
        "mode": {"type": "enum", "values": ["fast", "safe"]},
    }

    def test_valid_values_pass(self) -> None:
        values = {"name": "svc", "port": 8080, "ratio": 0.5, "debug": False, "mode": "fast"}
        self.assertEqual(validate_schema(values, self.SCHEMA), ())

    def test_bool_is_not_int(self) -> None:
        with self.assertRaises(ConfigValidationError) as ctx:
            validate_schema({"name": "x", "port": True}, {"port": {"type": "int"}})
        self.assertEqual(ctx.exception.errors, ("port: expected int, got bool",))

    def test_range_boundaries(self) -> None:
        schema = {"port": {"type": "range", "min": 1, "max": 10}}
        self.assertEqual(validate_schema({"port": 1}, schema), ())
        self.assertEqual(validate_schema({"port": 10}, schema), ())
        with self.assertRaises(ConfigValidationError):
            validate_schema({"port": 0}, schema)
        with self.assertRaises(ConfigValidationError):
            validate_schema({"port": 11}, schema)

    def test_enum_rejects_unknown(self) -> None:
        with self.assertRaises(ConfigValidationError) as ctx:
            validate_schema({"mode": "slow"}, {"mode": {"type": "enum", "values": ["fast"]}})
        self.assertIn("mode: must be one of ['fast']", ctx.exception.errors[0])

    def test_required_missing_and_sorted_errors(self) -> None:
        with self.assertRaises(ConfigValidationError) as ctx:
            validate_schema({}, {"b": {"type": "str", "required": True}, "a": {"type": "int", "required": True}})
        self.assertEqual(
            ctx.exception.errors,
            ("a: required key is missing", "b: required key is missing"),
        )

    def test_invalid_schema_definitions(self) -> None:
        with self.assertRaises(ConfigResolveError):
            validate_schema({}, {"a": {"type": "color"}})
        with self.assertRaises(ConfigResolveError):
            validate_schema({}, {"a": {"type": "enum"}})
        with self.assertRaises(ConfigResolveError):
            validate_schema({}, {"a": {"type": "range", "min": "1", "max": 2}})


class TestLintConfig(unittest.TestCase):
    def resolved(self, values, provenance):
        return ResolvedConfig(values=values, provenance=provenance)

    def test_rejects_non_resolved_input(self) -> None:
        with self.assertRaises(TypeError):
            lint_config({"a": 1})

    def test_clean_config_has_no_findings(self) -> None:
        cfg = self.resolved({"env": "staging", "api_key": "${API_KEY}"}, {"env": "base", "api_key": "base"})
        self.assertEqual(lint_config(cfg), ())

    def test_plaintext_secret_flagged_with_exact_path(self) -> None:
        cfg = self.resolved(
            {"db": {"password": "hunter2"}, "env": "dev"},
            {"db.password": "override", "env": "base"},
        )
        findings = lint_config(cfg)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, SECRET_RULE)
        self.assertEqual(findings[0].severity, ERROR)
        self.assertEqual(findings[0].key, "db.password")
        self.assertEqual(findings[0].layer, "override")

    def test_empty_and_reference_secrets_not_flagged(self) -> None:
        cfg = self.resolved({"token": "", "secret": "${SECRET}"}, {})
        self.assertEqual(lint_config(cfg), ())

    def test_debug_in_production_flagged(self) -> None:
        cfg = self.resolved({"env": "production", "debug": True}, {"debug": "production"})
        findings = lint_config(cfg)
        self.assertEqual([f.rule for f in findings], [DEBUG_RULE])
        self.assertEqual(findings[0].key, "debug")
        self.assertEqual(findings[0].severity, ERROR)

    def test_debug_false_or_non_production_not_flagged(self) -> None:
        self.assertEqual(lint_config(self.resolved({"env": "production", "debug": False}, {})), ())
        self.assertEqual(lint_config(self.resolved({"env": "dev", "debug": True}, {})), ())

    def test_missing_required_key(self) -> None:
        cfg = self.resolved({"env": "dev"}, {"env": "base"})
        findings = lint_config(cfg, schema={"db.host": {"type": "str", "required": True}})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, REQUIRED_RULE)
        self.assertEqual(findings[0].key, "db.host")
        self.assertEqual(findings[0].severity, ERROR)

    def test_optional_missing_key_not_flagged(self) -> None:
        cfg = self.resolved({"env": "dev"}, {"env": "base"})
        self.assertEqual(lint_config(cfg, schema={"db.host": {"type": "str"}}), ())

    def test_unused_override_key_flagged(self) -> None:
        cfg = self.resolved(
            {"env": "dev", "extra": {"flag": 1}},
            {"env": "base", "extra.flag": "override"},
        )
        findings = lint_config(cfg, schema={"env": {"type": "str"}}, override_layer="override")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, UNUSED_RULE)
        self.assertEqual(findings[0].severity, WARNING)
        self.assertEqual(findings[0].key, "extra.flag")
        self.assertEqual(findings[0].layer, "override")

    def test_declared_override_key_not_flagged(self) -> None:
        cfg = self.resolved({"env": "dev"}, {"env": "override"})
        self.assertEqual(
            lint_config(cfg, schema={"env": {"type": "str"}}, override_layer="override"), ()
        )

    def test_findings_sorted_deterministically(self) -> None:
        cfg = self.resolved(
            {"env": "production", "debug": True, "api_key": "abc", "a": {"secret": "x"}},
            {"debug": "production", "api_key": "base", "a.secret": "base"},
        )
        first = lint_config(cfg, schema={"zz": {"type": "str", "required": True}})
        self.assertEqual(first, lint_config(cfg, schema={"zz": {"type": "str", "required": True}}))
        keys = [(f.key, f.rule) for f in first]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [f.rule for f in first],
            [SECRET_RULE, SECRET_RULE, DEBUG_RULE, REQUIRED_RULE],
        )


if __name__ == "__main__":
    unittest.main()
