import unittest

from repo_ready.config_linter_l23_d04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_d04 import (
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    interpolate,
    resolve,
    resolve_chain,
    validate,
)


def make_layers(*layers: Layer) -> dict[str, Layer]:
    return {layer.name: layer for layer in layers}


def summary(findings: list[LintFinding]) -> list[tuple[str, str, str, str]]:
    """Map findings to ``(path, rule, layer, severity)`` for compact assertions."""
    return [(f.path, f.rule, f.layer, f.severity) for f in findings]


LAYERS = make_layers(
    Layer("base", {"app": {"name": "shop", "port": 8000, "tags": ["a"]}, "db": {"host": "localhost", "pool": 5}}),
    Layer("production", {"app": {"port": 443}, "db": {"host": "db.internal"}}, extends="base"),
    Layer("production-eu", {"db": {"pool": 20}, "app": {"tags": ["eu"]}}, extends="production"),
)


class TestInheritance(unittest.TestCase):
    def test_chain_runs_from_root_to_target(self) -> None:
        self.assertEqual(resolve_chain(LAYERS, "production-eu"), ("base", "production", "production-eu"))
        self.assertEqual(resolve_chain(LAYERS, "base"), ("base",))

    def test_deep_merge_overrides_leaves_and_replaces_lists(self) -> None:
        resolved = resolve(LAYERS, "production-eu")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "port": 443, "tags": ["eu"]}, "db": {"host": "db.internal", "pool": 20}},
        )

    def test_merge_does_not_mutate_layers(self) -> None:
        resolve(LAYERS, "production-eu")
        self.assertEqual(LAYERS["base"].values["app"]["tags"], ["a"])
        self.assertEqual(LAYERS["base"].values["db"]["pool"], 5)

    def test_two_layer_cycle(self) -> None:
        layers = make_layers(Layer("a", {}, extends="b"), Layer("b", {}, extends="a"))
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_cycle_reached_through_non_cyclic_layer(self) -> None:
        layers = make_layers(
            Layer("leaf", {}, extends="x"),
            Layer("x", {}, extends="y"),
            Layer("y", {}, extends="z"),
            Layer("z", {}, extends="x"),
        )
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "leaf")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "z", "x"))
        self.assertIn("x -> y -> z -> x", str(ctx.exception))

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(make_layers(Layer("a", {}, extends="a")), "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_unknown_layers(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve(LAYERS, "staging")
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_chain(make_layers(Layer("a", {}, extends="missing")), "a")
        self.assertEqual((ctx.exception.name, ctx.exception.referenced_by), ("missing", "a"))


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_the_layer_that_set_it(self) -> None:
        resolved = resolve(LAYERS, "production-eu")
        self.assertEqual(
            resolved.provenance,
            {
                "app.name": "base",
                "app.port": "production",
                "app.tags": "production-eu",
                "db.host": "production",
                "db.pool": "production-eu",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = make_layers(
            Layer("base", {"cache": {"host": "h", "port": 1}}),
            Layer("env", {"cache": "disabled"}, extends="base"),
        )
        resolved = resolve(layers, "env")
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "env"})

    def test_mapping_replacing_scalar_records_new_leaves(self) -> None:
        layers = make_layers(
            Layer("base", {"cache": {}}),
            Layer("env", {"cache": {"host": "h"}}, extends="base"),
        )
        resolved = resolve(layers, "env")
        self.assertEqual(resolved.values, {"cache": {"host": "h"}})
        self.assertEqual(resolved.provenance, {"cache.host": "env"})


class TestInterpolation(unittest.TestCase):
    def test_substitutes_embedded_and_whole_references(self) -> None:
        values = {"db": {"url": "postgres://${DB_HOST}:${DB_PORT}/app", "port": "${DB_PORT}"}, "n": 3}
        result = interpolate(values, {"DB_HOST": "db", "DB_PORT": 5432})
        self.assertEqual(result, {"db": {"url": "postgres://db:5432/app", "port": 5432}, "n": 3})

    def test_resolve_interpolates_when_variables_given(self) -> None:
        layers = make_layers(Layer("base", {"user": "${USER}", "items": ["${USER}-1"]}))
        resolved = resolve(layers, "base", variables={"USER": "svc"})
        self.assertEqual(resolved.values, {"user": "svc", "items": ["svc-1"]})
        self.assertEqual(resolve(layers, "base").values["user"], "${USER}")

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        values = {"b": "${MISSING}", "a": {"x": "pre-${ALSO_MISSING}-${OK}"}, "list": ["${MISSING}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"OK": "1"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("a.x", "ALSO_MISSING"), ("b", "MISSING"), ("list[0]", "MISSING")),
        )

    def test_malformed_references_are_errors(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"empty": "${}", "bad": "${1X}", "open": "x${OPEN"}, {"OPEN": "o", "1X": "y"})
        self.assertEqual(ctx.exception.unresolved, (("bad", "1X"), ("empty", ""), ("open", "${")))


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "name": FieldSpec("str", required=True),
        "port": FieldSpec("int", minimum=1, maximum=65535),
        "ratio": FieldSpec("float", minimum=0, maximum=1),
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("info", "warn")),
        "region": FieldSpec("str", required=True),
    }

    def test_valid_values(self) -> None:
        values = {"name": "a", "port": 80, "ratio": 1, "debug": False, "level": "info", "region": "eu"}
        self.assertEqual(validate(values, self.SCHEMA), [])

    def test_violations_are_sorted_and_specific(self) -> None:
        values = {"name": 5, "port": 70000, "ratio": -0.5, "debug": "yes", "level": "trace"}
        self.assertEqual(
            validate(values, self.SCHEMA),
            [
                SchemaViolation("debug", "expected bool, got str"),
                SchemaViolation("level", "value 'trace' is not one of ['info', 'warn']"),
                SchemaViolation("name", "expected str, got int"),
                SchemaViolation("port", "value 70000 is above maximum 65535"),
                SchemaViolation("ratio", "value -0.5 is below minimum 0"),
                SchemaViolation("region", "required key is missing"),
            ],
        )

    def test_bool_is_not_a_number(self) -> None:
        self.assertEqual(
            validate({"port": True, "name": "a", "region": "eu"}, self.SCHEMA),
            [SchemaViolation("port", "expected int, got bool")],
        )
        self.assertEqual(validate({"port": 1.5}, {"port": FieldSpec("int")}), [SchemaViolation("port", "expected int, got float")])

    def test_nested_dotted_paths(self) -> None:
        schema = {"db.pool": FieldSpec("int", required=True, minimum=1)}
        self.assertEqual(validate({"db": {"pool": 0}}, schema), [SchemaViolation("db.pool", "value 0 is below minimum 1")])
        self.assertEqual(validate({"db": {}}, schema), [SchemaViolation("db.pool", "required key is missing")])

    def test_invalid_specs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLintRules(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        schema = {"app.name": FieldSpec("str", required=True)}
        self.assertEqual(lint_config(LAYERS, "production-eu", schema), [])

    def test_secret_like_key_with_plaintext_value(self) -> None:
        layers = make_layers(
            Layer("base", {"db": {"password": "hunter2", "api_key": "${API_KEY}", "token": ""}}),
            Layer("dev", {"db": {"password": "dev-pass"}}, extends="base"),
        )
        self.assertEqual(
            summary(lint_config(layers, "dev")),
            [("db.password", "secret-plaintext", "base", "error"), ("db.password", "secret-plaintext", "dev", "error")],
        )

    def test_credential_looking_value_under_innocent_key(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        layers = make_layers(Layer("base", {"storage": {"id": aws_key, "region": "eu"}}))
        findings = lint_config(layers, "base")
        self.assertEqual(summary(findings), [("storage.id", "secret-plaintext", "base", "error")])
        self.assertIn("looks like a credential", findings[0].message)
        self.assertNotIn(aws_key, findings[0].message)

    def test_production_debug_flag(self) -> None:
        layers = make_layers(
            Layer("base", {"debug": True, "web": {"DEBUG_MODE": "true"}, "worker": {"debug": False}}),
            Layer("production", {"web": {"timeout": 5}}, extends="base"),
            Layer("dev", {}, extends="base"),
        )
        self.assertEqual(
            summary(lint_config(layers, "production", schema={"web.timeout": FieldSpec("int")})),
            [("debug", "production-debug", "base", "error"), ("web.DEBUG_MODE", "production-debug", "base", "error")],
        )
        self.assertEqual(lint_config(layers, "dev"), [])

    def test_production_debug_provenance_points_at_overriding_layer(self) -> None:
        layers = make_layers(
            Layer("base", {"debug": False}),
            Layer("prod", {}, extends="base"),
            Layer("hotfix", {"debug": 1}, extends="prod"),
        )
        self.assertEqual(summary(lint_config(layers, "hotfix")), [("debug", "production-debug", "hotfix", "error")])
        self.assertEqual(lint_config(layers, "hotfix", production_layers={"live"}), [])

    def test_missing_required_keys(self) -> None:
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.region": FieldSpec("str", required=True),
            "app.owner": FieldSpec("str"),
        }
        self.assertEqual(
            summary(lint_config(LAYERS, "production", schema)),
            [("app.region", "missing-required", "production", "error")],
        )

    def test_unused_override_keys(self) -> None:
        layers = make_layers(
            Layer("base", {"db": {"host": "h"}}),
            Layer("staging", {"db": {"hots": "typo", "host": "s"}, "feature": {"x": 1}}, extends="base"),
            Layer("staging-1", {"db": {"hots": "again"}, "extra": 2}, extends="staging"),
        )
        self.assertEqual(
            summary(lint_config(layers, "staging-1", schema={"feature.x": FieldSpec("int")})),
            [("db.hots", "unused-override", "staging", "warning"), ("extra", "unused-override", "staging-1", "warning")],
        )

    def test_findings_are_deterministic_and_sorted(self) -> None:
        layers = make_layers(
            Layer("base", {"z": {"secret": "s3cr3t"}, "debug": "on"}),
            Layer("production", {"a": {"typo": 1}, "z": {"secret": "other"}}, extends="base"),
        )
        schema = {"m.required": FieldSpec("str", required=True)}
        first = lint_config(layers, "production", schema)
        self.assertEqual(first, lint_config(layers, "production", schema))
        self.assertEqual(
            summary(first),
            [
                ("a.typo", "unused-override", "production", "warning"),
                ("debug", "production-debug", "base", "error"),
                ("m.required", "missing-required", "production", "error"),
                ("z.secret", "secret-plaintext", "base", "error"),
                ("z.secret", "secret-plaintext", "production", "error"),
            ],
        )

    def test_lint_propagates_cycles(self) -> None:
        layers = make_layers(Layer("a", {}, extends="b"), Layer("b", {}, extends="a"))
        with self.assertRaises(InheritanceCycleError):
            lint_config(layers, "a")


if __name__ == "__main__":
    unittest.main()
