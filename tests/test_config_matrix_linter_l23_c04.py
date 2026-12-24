import unittest

from repo_ready.config_linter_l23_c04 import (
    ERROR,
    RULE_MISSING_REQUIRED,
    RULE_PRODUCTION_DEBUG,
    RULE_SCHEMA_VIOLATION,
    RULE_SECRET_PLAINTEXT,
    RULE_UNUSED_OVERRIDE,
    WARNING,
    Finding,
    lint,
    render_findings,
)
from repo_ready.config_resolver_l23_c04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    inheritance_chain,
    resolve,
    validate,
)


def _layers(*layers: Layer) -> dict[str, Layer]:
    return {layer.name: layer for layer in layers}


BASE = Layer("base", {"app": {"name": "svc", "debug": False}, "db": {"host": "localhost", "pool": {"size": 5}}})
PROD = Layer("prod", {"db": {"host": "db.internal", "pool": {"size": 20}}}, extends="base")
OVERRIDE = Layer("prod-override", {"db": {"pool": {"size": 50}}}, extends="prod")


class TestInheritance(unittest.TestCase):
    def test_chain_runs_from_root_to_target(self) -> None:
        layers = _layers(BASE, PROD, OVERRIDE)
        self.assertEqual(inheritance_chain(layers, "prod-override"), ("base", "prod", "prod-override"))

    def test_cycle_is_detected_with_path(self) -> None:
        layers = _layers(Layer("a", {}, extends="b"), Layer("b", {}, extends="c"), Layer("c", {}, extends="a"))
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain(_layers(Layer("a", {}, extends="a")), "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_from_outside_reports_only_the_loop(self) -> None:
        layers = _layers(Layer("leaf", {}, extends="a"), Layer("a", {}, extends="b"), Layer("b", {}, extends="a"))
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain(layers, "leaf")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_unknown_layers_raise(self) -> None:
        with self.assertRaises(UnknownLayerError):
            inheritance_chain({}, "missing")
        with self.assertRaises(UnknownLayerError):
            inheritance_chain(_layers(Layer("a", {}, extends="ghost")), "a")

    def test_deep_merge_keeps_untouched_siblings(self) -> None:
        resolved = resolve(_layers(BASE, PROD, OVERRIDE), "prod-override")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "svc", "debug": False}, "db": {"host": "db.internal", "pool": {"size": 50}}},
        )

    def test_merge_does_not_mutate_layers(self) -> None:
        layers = _layers(Layer("base", {"tags": ["a"]}), Layer("env", {"x": 1}, extends="base"))
        resolved = resolve(layers, "env")
        resolved.values["tags"].append("b")
        self.assertEqual(layers["base"].values, {"tags": ["a"]})

    def test_invalid_keys_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            resolve(_layers(Layer("base", {"a.b": 1})), "base")
        with self.assertRaises(ConfigError):
            resolve(_layers(Layer("base", {"a": {"": 1}})), "base")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_the_layer_that_set_it(self) -> None:
        resolved = resolve(_layers(BASE, PROD, OVERRIDE), "prod-override")
        self.assertEqual(
            resolved.provenance,
            {"app.debug": "base", "app.name": "base", "db.host": "prod", "db.pool.size": "prod-override"},
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = _layers(Layer("base", {"db": {"host": "h", "port": 1}}), Layer("env", {"db": "sqlite"}, extends="base"))
        resolved = resolve(layers, "env")
        self.assertEqual(resolved.values, {"db": "sqlite"})
        self.assertEqual(resolved.provenance, {"db": "env"})

    def test_mapping_replacing_scalar_takes_over_provenance(self) -> None:
        layers = _layers(Layer("base", {"db": "sqlite"}), Layer("env", {"db": {"host": "h"}}, extends="base"))
        resolved = resolve(layers, "env")
        self.assertEqual(resolved.values, {"db": {"host": "h"}})
        self.assertEqual(resolved.provenance, {"db.host": "env"})

    def test_layer_paths_list_declared_leaves(self) -> None:
        resolved = resolve(_layers(BASE, PROD, OVERRIDE), "prod-override")
        self.assertEqual(resolved.layer_paths["prod"], frozenset({"db.host", "db.pool.size"}))
        self.assertEqual(resolved.chain, ("base", "prod", "prod-override"))

    def test_flatten_produces_sorted_dotted_paths(self) -> None:
        self.assertEqual(list(flatten({"b": {"y": 1, "x": 2}, "a": 3})), ["a", "b.x", "b.y"])


class TestInterpolation(unittest.TestCase):
    def test_references_are_substituted_including_lists(self) -> None:
        layers = _layers(Layer("base", {"url": "https://${HOST}:${PORT}/", "hosts": ["${HOST}"]}))
        resolved = resolve(layers, "base", {"HOST": "example.test", "PORT": "8443"})
        self.assertEqual(resolved.values, {"url": "https://example.test:8443/", "hosts": ["example.test"]})
        self.assertEqual(resolved.raw_values["url"], "https://${HOST}:${PORT}/")

    def test_unknown_variable_fails_closed(self) -> None:
        layers = _layers(Layer("base", {"db": {"url": "${DB_URL}", "user": "${DB_USER}"}, "ok": "${HOST}"}))
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve(layers, "base", {"HOST": "h"})
        self.assertEqual(ctx.exception.unresolved, (("db.url", "${DB_URL}"), ("db.user", "${DB_USER}")))

    def test_missing_variables_mapping_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            resolve(_layers(Layer("base", {"a": "${A}"})), "base")

    def test_invalid_and_unterminated_references_fail(self) -> None:
        layers = _layers(Layer("base", {"bad": "${not-valid}", "open": "x${A"}))
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve(layers, "base", {"A": "1", "not-valid": "2"})
        self.assertEqual(ctx.exception.unresolved, (("bad", "${not-valid}"), ("open", "${")))

    def test_substituted_values_are_not_reinterpolated(self) -> None:
        resolved = resolve(_layers(Layer("base", {"a": "${A}"})), "base", {"A": "${B}"})
        self.assertEqual(resolved.values, {"a": "${B}"})


class TestSchema(unittest.TestCase):
    def test_valid_values_pass(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
        }
        values = {"name": "svc", "port": 80, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate(values, schema), [])

    def test_violations_are_reported_sorted(self) -> None:
        schema = {
            "z.name": FieldSpec("str", required=True),
            "port": FieldSpec("int", maximum=10),
            "count": FieldSpec("int"),
            "ratio": FieldSpec("float", minimum=0.5),
            "flag": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info",)),
            "optional": FieldSpec("str"),
        }
        values = {"port": 11, "count": True, "ratio": 0.1, "flag": "yes", "level": "debug"}
        result = [(v.path, v.code) for v in validate(values, schema)]
        self.assertEqual(
            result,
            [
                ("count", "type"),
                ("flag", "type"),
                ("level", "enum"),
                ("port", "range"),
                ("ratio", "range"),
                ("z.name", "required"),
            ],
        )

    def test_mapping_at_leaf_path_is_a_type_error(self) -> None:
        self.assertEqual(validate({"a": {"b": 1}}, {"a": FieldSpec("int")})[0].code, "type")

    def test_field_spec_rejects_inconsistent_options(self) -> None:
        for kwargs in (
            {"type": "list"},
            {"type": "enum"},
            {"type": "str", "choices": ("a",)},
            {"type": "bool", "minimum": 0},
        ):
            with self.assertRaises(ValueError):
                FieldSpec(**kwargs)


class TestLinter(unittest.TestCase):
    def test_plaintext_secret_key_is_flagged_with_provenance(self) -> None:
        layers = _layers(
            Layer("base", {"db": {"password": "hunter2", "api_token": "${TOKEN}", "user": "app"}}),
        )
        findings = lint(resolve(layers, "base", {"TOKEN": "t"}))
        self.assertEqual(
            findings,
            [
                Finding(
                    RULE_SECRET_PLAINTEXT,
                    "db.password",
                    ERROR,
                    "base",
                    "secret-like key holds a plaintext value; use ${VAR}",
                )
            ],
        )

    def test_credential_shaped_values_are_flagged_under_any_key(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = _layers(Layer("base", {"aws": {"id": aws_key}, "cert": pem, "note": "AKIA-short"}))
        findings = lint(resolve(layers, "base"))
        self.assertEqual([(f.rule, f.path) for f in findings], [(RULE_SECRET_PLAINTEXT, "aws.id"), (RULE_SECRET_PLAINTEXT, "cert")])
        self.assertIn("AWS access key id", findings[0].message)
        self.assertIn("private key", findings[1].message)

    def test_production_debug_flag_is_flagged(self) -> None:
        layers = _layers(
            Layer("base", {"app": {"debug": False}, "debug_mode": True}),
            Layer("prod", {"app": {"debug": "${DEBUG}"}, "debug_mode": False}, extends="base"),
        )
        findings = lint(resolve(layers, "prod", {"DEBUG": "true"}))
        self.assertEqual(len(findings), 1)
        self.assertEqual((findings[0].rule, findings[0].path, findings[0].layer), (RULE_PRODUCTION_DEBUG, "app.debug", "prod"))
        self.assertEqual(findings[0].severity, ERROR)

    def test_debug_flag_outside_production_is_allowed(self) -> None:
        layers = _layers(Layer("base", {"debug": True}), Layer("staging", {"debug": True}, extends="base"))
        resolved = resolve(layers, "staging")
        self.assertEqual(lint(resolved), [])
        self.assertEqual([f.rule for f in lint(resolved, production=True)], [RULE_PRODUCTION_DEBUG])

    def test_missing_required_key_is_flagged(self) -> None:
        resolved = resolve(_layers(Layer("base", {"app": {"name": "svc"}})), "base")
        schema = {"app.name": FieldSpec("str", required=True), "app.port": FieldSpec("int", required=True)}
        self.assertEqual(
            lint(resolved, schema),
            [Finding(RULE_MISSING_REQUIRED, "app.port", ERROR, None, "required key is missing")],
        )

    def test_schema_violation_carries_layer(self) -> None:
        layers = _layers(Layer("base", {"port": 80}), Layer("env", {"port": "eighty"}, extends="base"))
        findings = lint(resolve(layers, "env"), {"port": FieldSpec("int")})
        self.assertEqual([(f.rule, f.path, f.layer) for f in findings], [(RULE_SCHEMA_VIOLATION, "port", "env")])

    def test_unused_override_key_is_flagged(self) -> None:
        layers = _layers(
            BASE,
            PROD,
            Layer("prod-override", {"db": {"pool": {"size": 50, "sise": 9}}, "feature": True}, extends="prod"),
        )
        findings = lint(resolve(layers, "prod-override"), {"feature": FieldSpec("bool")})
        self.assertEqual(
            findings,
            [
                Finding(
                    RULE_UNUSED_OVERRIDE,
                    "db.pool.sise",
                    WARNING,
                    "prod-override",
                    "override key is not defined by any parent layer or the schema",
                )
            ],
        )

    def test_single_layer_has_no_unused_overrides(self) -> None:
        self.assertEqual(lint(resolve(_layers(Layer("base", {"anything": 1})), "base")), [])

    def test_findings_are_sorted_by_severity_then_path(self) -> None:
        layers = _layers(
            Layer("base", {"z": {"secret": "hunter2"}, "a": 1}),
            Layer("production", {"b_extra": 1, "debug": "on", "a": 2}, extends="base"),
        )
        resolved = resolve(layers, "production")
        findings = lint(resolved, {"m": FieldSpec("str", required=True)})
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in findings],
            [
                (ERROR, "debug", RULE_PRODUCTION_DEBUG),
                (ERROR, "m", RULE_MISSING_REQUIRED),
                (ERROR, "z.secret", RULE_SECRET_PLAINTEXT),
                (WARNING, "b_extra", RULE_UNUSED_OVERRIDE),
                (WARNING, "debug", RULE_UNUSED_OVERRIDE),
            ],
        )
        self.assertEqual(findings, lint(resolved, {"m": FieldSpec("str", required=True)}))

    def test_render_findings_is_line_per_finding(self) -> None:
        findings = [
            Finding(RULE_SECRET_PLAINTEXT, "db.password", ERROR, "base", "msg"),
            Finding(RULE_MISSING_REQUIRED, "app.port", ERROR, None, "missing"),
        ]
        self.assertEqual(
            render_findings(findings),
            "error secret-plaintext db.password [base]: msg\nerror missing-required app.port [-]: missing\n",
        )


if __name__ == "__main__":
    unittest.main()
