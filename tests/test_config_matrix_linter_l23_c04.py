import unittest

from repo_ready.config_linter_l23_c04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_c04 import (
    OVERRIDE_LAYER,
    ConfigLayer,
    FieldSpec,
    InheritanceCycleError,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve_chain,
    resolve_config,
    validate_schema,
)


def _layers() -> dict[str, ConfigLayer]:
    return {
        "base": ConfigLayer({"app": {"name": "shop", "debug": False, "workers": 2}, "db": {"host": "localhost", "port": 5432}}),
        "staging": ConfigLayer({"app": {"workers": 4}, "db": {"host": "db.staging"}}, extends="base"),
        "prod": ConfigLayer({"app": {"workers": 8}, "db": {"host": "db.prod"}}, extends="staging"),
    }


class TestInheritance(unittest.TestCase):
    def test_chain_runs_from_root_to_environment(self) -> None:
        self.assertEqual(resolve_chain(_layers(), "prod"), ("base", "staging", "prod"))

    def test_self_cycle_is_detected(self) -> None:
        layers = {"base": ConfigLayer({}, extends="base")}
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "base")
        self.assertEqual(ctx.exception.cycle, ("base", "base"))

    def test_multi_layer_cycle_is_detected(self) -> None:
        layers = {
            "a": ConfigLayer({}, extends="b"),
            "b": ConfigLayer({}, extends="c"),
            "c": ConfigLayer({}, extends="a"),
            "env": ConfigLayer({}, extends="a"),
        }
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "env")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_unknown_environment_and_parent(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_chain(_layers(), "qa")
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_chain({"env": ConfigLayer({}, extends="missing")}, "env")
        self.assertEqual((ctx.exception.name, ctx.exception.referenced_by), ("missing", "env"))

    def test_deep_merge_base_environment_override(self) -> None:
        resolved = resolve_config(_layers(), "prod", override={"db": {"port": 6432}})
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "debug": False, "workers": 8}, "db": {"host": "db.prod", "port": 6432}},
        )
        self.assertEqual(resolved.chain, ("base", "staging", "prod", OVERRIDE_LAYER))

    def test_layer_values_are_not_mutated(self) -> None:
        layers = _layers()
        resolve_config(layers, "prod", override={"app": {"extra": {"x": 1}}})
        self.assertEqual(layers["base"].values["app"], {"name": "shop", "debug": False, "workers": 2})


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_the_layer_that_set_it(self) -> None:
        resolved = resolve_config(_layers(), "prod", override={"db": {"port": 6432}})
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.workers": "prod",
                "db.host": "prod",
                "db.port": OVERRIDE_LAYER,
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = {
            "base": ConfigLayer({"cache": {"ttl": 60, "size": 10}}),
            "env": ConfigLayer({"cache": "disabled"}, extends="base"),
        }
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "env"})

    def test_mapping_replacing_scalar_records_new_leaves(self) -> None:
        layers = {
            "base": ConfigLayer({"cache": "disabled"}),
            "env": ConfigLayer({"cache": {"ttl": 60}}, extends="base"),
        }
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.provenance, {"cache.ttl": "env"})

    def test_lists_are_replaced_as_leaves(self) -> None:
        layers = {
            "base": ConfigLayer({"hosts": ["a", "b"]}),
            "env": ConfigLayer({"hosts": ["c"]}, extends="base"),
        }
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"hosts": ["c"]})
        self.assertEqual(resolved.provenance, {"hosts": "env"})

    def test_flatten_uses_dotted_paths(self) -> None:
        self.assertEqual(flatten({"b": {"c": {"d": 1}}, "a": 2}), {"a": 2, "b.c.d": 1})


class TestInterpolation(unittest.TestCase):
    def test_variables_are_expanded_in_nested_strings_and_lists(self) -> None:
        values = {"db": {"url": "postgres://${DB_HOST}:${DB_PORT}/app", "port": 5432}, "hosts": ["${DB_HOST}"]}
        result = interpolate(values, {"DB_HOST": "db.prod", "DB_PORT": 6432})
        self.assertEqual(result, {"db": {"url": "postgres://db.prod:6432/app", "port": 5432}, "hosts": ["db.prod"]})

    def test_substituted_values_are_not_rescanned(self) -> None:
        self.assertEqual(interpolate({"a": "${X}"}, {"X": "${Y}"}), {"a": "${Y}"})

    def test_unresolved_variables_fail_closed_with_sorted_paths(self) -> None:
        values = {"z": "${MISSING_Z}", "a": {"b": "x-${MISSING_A}-${OK}"}, "l": ["${MISSING_L}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"OK": "1"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("a.b", "MISSING_A"), ("l[0]", "MISSING_L"), ("z", "MISSING_Z")),
        )
        self.assertIn("a.b: ${MISSING_A}", str(ctx.exception))

    def test_malformed_references_fail_closed(self) -> None:
        for text in ("${}", "${BAD-NAME}", "${UNCLOSED"):
            with self.subTest(text=text), self.assertRaises(UnresolvedVariableError):
                interpolate({"key": text}, {"UNCLOSED": "x", "BAD-NAME": "x"})


class TestSchemaValidation(unittest.TestCase):
    def test_valid_values_pass(self) -> None:
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.workers": FieldSpec("int", minimum=1, maximum=16),
            "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "app.debug": FieldSpec("bool"),
            "app.mode": FieldSpec("enum", choices=("fast", "safe")),
            "app.optional": FieldSpec("str"),
        }
        values = {"app": {"name": "shop", "workers": 4, "ratio": 0.5, "debug": False, "mode": "safe"}}
        self.assertEqual(validate_schema(values, schema), [])

    def test_violations_are_reported_sorted(self) -> None:
        schema = {
            "z.required": FieldSpec("str", required=True),
            "app.name": FieldSpec("str"),
            "app.workers": FieldSpec("int", minimum=1, maximum=16),
            "app.count": FieldSpec("int"),
            "app.ratio": FieldSpec("float", maximum=1.0),
            "app.debug": FieldSpec("bool"),
            "app.mode": FieldSpec("enum", choices=("fast", "safe")),
        }
        values = {"app": {"name": 3, "workers": 32, "count": True, "ratio": 1.5, "debug": "yes", "mode": "slow"}}
        violations = validate_schema(values, schema)
        self.assertEqual(
            [(v.path, v.code) for v in violations],
            [
                ("app.count", "type-mismatch"),
                ("app.debug", "type-mismatch"),
                ("app.mode", "enum-mismatch"),
                ("app.name", "type-mismatch"),
                ("app.ratio", "out-of-range"),
                ("app.workers", "out-of-range"),
                ("z.required", "missing-required"),
            ],
        )
        self.assertIsInstance(violations[0], SchemaViolation)

    def test_float_accepts_int(self) -> None:
        self.assertEqual(validate_schema({"ratio": 1}, {"ratio": FieldSpec("float")}), [])

    def test_invalid_specs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        self.assertEqual(lint_config(_layers(), "prod"), [])

    def test_secret_named_key_with_literal_value(self) -> None:
        layers = {"base": ConfigLayer({"db": {"password": "hunter2", "api_key": "${API_KEY}", "token_ttl": 3600}})}
        findings = lint_config(layers, "base")
        self.assertEqual(
            findings,
            [
                LintFinding(
                    "secret-plaintext",
                    "error",
                    "db.password",
                    "base",
                    "db.password holds a plaintext secret; use a ${VAR} reference",
                )
            ],
        )
        self.assertNotIn("hunter2", findings[0].message)

    def test_secret_shaped_value_under_any_key(self) -> None:
        layers = {"base": ConfigLayer({"aws": {"key_id": "AKIA" + "ABCD" * 4}})}
        findings = lint_config(layers, "base")
        self.assertEqual([(f.rule, f.path, f.layer) for f in findings], [("secret-plaintext", "aws.key_id", "base")])

    def test_secret_provenance_points_at_override(self) -> None:
        findings = lint_config(_layers(), "staging", override={"db": {"host": "db.staging", "secret": "hunter2"}})
        secret = [f for f in findings if f.rule == "secret-plaintext"]
        self.assertEqual([(f.path, f.layer) for f in secret], [("db.secret", OVERRIDE_LAYER)])

    def test_production_debug_flag(self) -> None:
        layers = _layers()
        layers["prod"] = ConfigLayer({"app": {"debug": True}, "sql_debug": "on", "debug_toolbar": 0}, extends="staging")
        findings = lint_config(layers, "prod")
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [
                ("production-debug", "error", "app.debug", "prod"),
                ("production-debug", "error", "sql_debug", "prod"),
            ],
        )

    def test_debug_flag_outside_production_is_allowed(self) -> None:
        layers = _layers()
        layers["staging"] = ConfigLayer({"app": {"debug": True}}, extends="base")
        self.assertEqual(lint_config(layers, "staging"), [])
        self.assertEqual(len(lint_config(layers, "staging", production_environments={"staging"})), 1)

    def test_missing_required_keys(self) -> None:
        schema = {"app.name": FieldSpec("str", required=True), "app.region": FieldSpec("str", required=True)}
        findings = lint_config(_layers(), "prod", schema=schema)
        self.assertEqual(
            findings,
            [LintFinding("missing-required", "error", "app.region", "", "required key app.region is missing")],
        )

    def test_unused_override_keys(self) -> None:
        schema = {"feature.beta": FieldSpec("bool")}
        override = {"db": {"port": 6432, "hots": "typo"}, "feature": {"beta": True}}
        findings = lint_config(_layers(), "prod", override=override, schema=schema)
        self.assertEqual(
            findings,
            [
                LintFinding(
                    "unused-override",
                    "warning",
                    "db.hots",
                    OVERRIDE_LAYER,
                    "override key db.hots is not defined by any inherited layer or the schema",
                )
            ],
        )

    def test_findings_are_sorted_by_severity_then_path(self) -> None:
        layers = {
            "base": ConfigLayer({"z": {"password": "hunter2"}, "app": {"debug": True}}),
            "prod": ConfigLayer({}, extends="base"),
        }
        override = {"a": {"unknown": 1}, "b": {"token": "hunter2"}}
        schema = {"m.required": FieldSpec("int", required=True)}
        findings = lint_config(layers, "prod", override=override, schema=schema)
        self.assertEqual(
            [(f.severity, f.path, f.rule, f.layer) for f in findings],
            [
                ("error", "app.debug", "production-debug", "base"),
                ("error", "b.token", "secret-plaintext", OVERRIDE_LAYER),
                ("error", "m.required", "missing-required", ""),
                ("error", "z.password", "secret-plaintext", "base"),
                ("warning", "a.unknown", "unused-override", OVERRIDE_LAYER),
                ("warning", "b.token", "unused-override", OVERRIDE_LAYER),
            ],
        )
        self.assertEqual(findings, lint_config(layers, "prod", override=override, schema=schema))

    def test_cycles_propagate_from_linter(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            lint_config({"prod": ConfigLayer({}, extends="prod")}, "prod")


if __name__ == "__main__":
    unittest.main()
