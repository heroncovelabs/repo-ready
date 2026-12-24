import unittest

from repo_ready.config_linter_l23_d04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    is_production_chain,
    lint_config,
)
from repo_ready.config_resolver_l23_d04 import (
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnresolvedVariableError,
    interpolate,
    merge_layers,
    resolve,
    resolve_chain,
    validate,
)


def _layers(*layers: Layer) -> dict[str, Layer]:
    return {layer.name: layer for layer in layers}


class TestInheritance(unittest.TestCase):
    def setUp(self) -> None:
        self.layers = _layers(
            Layer("base", {"app": {"name": "svc", "port": 8000}, "db": {"host": "localhost", "pool": {"size": 5}}}),
            Layer("staging", {"db": {"host": "db.staging", "pool": {"size": 10}}}, extends="base"),
            Layer("override", {"app": {"port": 9000}}, extends="staging"),
        )

    def test_chain_is_root_first(self) -> None:
        self.assertEqual(resolve_chain(self.layers, "override"), ("base", "staging", "override"))

    def test_deep_merge_keeps_untouched_siblings(self) -> None:
        resolved = resolve(self.layers, "override")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "svc", "port": 9000}, "db": {"host": "db.staging", "pool": {"size": 10}}},
        )

    def test_provenance_tracks_last_layer_per_leaf(self) -> None:
        resolved = resolve(self.layers, "override")
        self.assertEqual(
            resolved.provenance,
            {"app.name": "base", "app.port": "override", "db.host": "staging", "db.pool.size": "staging"},
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        merged = merge_layers([Layer("base", {"db": {"host": "h", "port": 1}}), Layer("env", {"db": "sqlite"})])
        self.assertEqual(merged.values, {"db": "sqlite"})
        self.assertEqual(merged.provenance, {"db": "env"})

    def test_mapping_replacing_scalar(self) -> None:
        merged = merge_layers([Layer("base", {"db": "sqlite"}), Layer("env", {"db": {"host": "h"}})])
        self.assertEqual(merged.values, {"db": {"host": "h"}})
        self.assertEqual(merged.provenance, {"db.host": "env"})

    def test_lists_replace_rather_than_merge(self) -> None:
        merged = merge_layers([Layer("base", {"hosts": ["a", "b"]}), Layer("env", {"hosts": ["c"]})])
        self.assertEqual(merged.values, {"hosts": ["c"]})

    def test_layers_are_not_mutated(self) -> None:
        resolve(self.layers, "override")
        self.assertEqual(self.layers["base"].values["db"]["pool"], {"size": 5})

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(_layers(Layer("a", {}, extends="a")), "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_path(self) -> None:
        layers = _layers(
            Layer("top", {}, extends="a"),
            Layer("a", {}, extends="b"),
            Layer("b", {}, extends="a"),
        )
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(ctx.exception))

    def test_undefined_parent(self) -> None:
        with self.assertRaises(KeyError):
            resolve_chain(_layers(Layer("env", {}, extends="missing")), "env")

    def test_dotted_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            merge_layers([Layer("base", {"a.b": 1})])


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_list_values(self) -> None:
        values = {"db": {"url": "postgres://${HOST}:${PORT}/app"}, "hosts": ["${HOST}"], "n": 3}
        self.assertEqual(
            interpolate(values, {"HOST": "h", "PORT": "5432"}),
            {"db": {"url": "postgres://h:5432/app"}, "hosts": ["h"], "n": 3},
        )

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        values = {"b": "${MISSING}", "a": {"x": "${ALSO}-${HOST}"}, "l": ["${GONE}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"HOST": "h"})
        self.assertEqual(
            ctx.exception.problems,
            (("a.x", "${ALSO}"), ("b", "${MISSING}"), ("l[0]", "${GONE}")),
        )

    def test_malformed_and_unterminated_references(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${1BAD}", "b": "x${OPEN"}, {"1BAD": "v", "OPEN": "v"})
        self.assertEqual(ctx.exception.problems, (("a", "${1BAD}"), ("b", "${")))

    def test_resolve_raises_on_unresolved(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            resolve(_layers(Layer("base", {"token": "${TOKEN}"})), "base")


class TestSchemaValidation(unittest.TestCase):
    def test_valid_values_produce_no_issues(self) -> None:
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.port": FieldSpec("int", minimum=1, maximum=65535),
            "app.ratio": FieldSpec("float", minimum=0, maximum=1),
            "app.debug": FieldSpec("bool"),
            "app.mode": FieldSpec("enum", choices=("fast", "safe")),
            "app.optional": FieldSpec("str"),
        }
        values = {"app": {"name": "svc", "port": 80, "ratio": 1, "debug": False, "mode": "safe"}}
        self.assertEqual(validate(values, schema), [])

    def test_issues_are_sorted_and_typed(self) -> None:
        schema = {
            "z.required": FieldSpec("str", required=True),
            "a.port": FieldSpec("int", minimum=1, maximum=10),
            "a.low": FieldSpec("float", minimum=0.5),
            "a.flag": FieldSpec("bool"),
            "a.count": FieldSpec("int"),
            "a.mode": FieldSpec("enum", choices=("x",)),
            "a.name": FieldSpec("str"),
        }
        values = {"a": {"port": 11, "low": 0.1, "flag": "yes", "count": True, "mode": "y", "name": 5}}
        issues = validate(values, schema)
        self.assertEqual(
            [issue.path for issue in issues],
            ["a.count", "a.flag", "a.low", "a.mode", "a.name", "a.port", "z.required"],
        )
        messages = {issue.path: issue.message for issue in issues}
        self.assertEqual(messages["a.count"], "expected int, got bool")
        self.assertIn("above maximum", messages["a.port"])
        self.assertIn("below minimum", messages["a.low"])
        self.assertEqual(messages["z.required"], "required key is missing")

    def test_invalid_specs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)


class TestLinter(unittest.TestCase):
    def test_plaintext_secret_by_key_name(self) -> None:
        layers = _layers(
            Layer("base", {"db": {"password": "hunter2", "api_key": "${API_KEY}", "user": "app"}}),
        )
        self.assertEqual(
            lint_config(layers, "base"),
            [Finding(SECRET_PLAINTEXT, ERROR, "db.password", "base", "secret-like value stored in plaintext")],
        )

    def test_plaintext_secret_by_value_shape(self) -> None:
        aws_id = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = _layers(Layer("base", {"cloud": {"id": aws_id, "cert": pem}}))
        findings = lint_config(layers, "base")
        self.assertEqual([(f.rule, f.path) for f in findings], [(SECRET_PLAINTEXT, "cloud.cert"), (SECRET_PLAINTEXT, "cloud.id")])

    def test_secret_provenance_points_at_setting_layer(self) -> None:
        layers = _layers(
            Layer("base", {"auth": {"token": "${TOKEN}"}}),
            Layer("dev", {"auth": {"token": "hunter2"}}, extends="base"),
        )
        [finding] = lint_config(layers, "dev")
        self.assertEqual((finding.path, finding.layer), ("auth.token", "dev"))

    def test_production_debug_flags(self) -> None:
        layers = _layers(
            Layer("base", {"debug": False, "app": {"sql_debug": "true", "debugger_port": 1}}),
            Layer("prod", {"debug": True}, extends="base"),
        )
        findings = lint_config(layers, "prod")
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [
                (PRODUCTION_DEBUG, ERROR, "app.sql_debug", "base"),
                (PRODUCTION_DEBUG, ERROR, "debug", "prod"),
            ],
        )

    def test_debug_allowed_outside_production(self) -> None:
        layers = _layers(Layer("base", {"debug": True}), Layer("dev", {"debug": True}, extends="base"))
        self.assertEqual(lint_config(layers, "dev"), [])
        self.assertEqual([f.rule for f in lint_config(layers, "dev", production=True)], [PRODUCTION_DEBUG])

    def test_is_production_chain(self) -> None:
        self.assertTrue(is_production_chain(("base", "Production")))
        self.assertFalse(is_production_chain(("base", "staging")))

    def test_missing_required_keys(self) -> None:
        layers = _layers(Layer("base", {"app": {"name": "svc", "empty": None}}))
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.empty": FieldSpec("str", required=True),
            "db.host": FieldSpec("str", required=True),
            "db.port": FieldSpec("int"),
        }
        self.assertEqual(
            lint_config(layers, "base", schema),
            [Finding(MISSING_REQUIRED, ERROR, "db.host", None, "required key is missing")],
        )

    def test_unused_override_keys(self) -> None:
        layers = _layers(
            Layer("base", {"app": {"port": 80}}),
            Layer("staging", {"app": {"port": 81, "prot": 82, "workers": 4}, "extra": {"x": 1}}, extends="base"),
        )
        schema = {"app.workers": FieldSpec("int")}
        findings = lint_config(layers, "staging", schema)
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [
                (UNUSED_OVERRIDE, WARNING, "app.prot", "staging"),
                (UNUSED_OVERRIDE, WARNING, "extra.x", "staging"),
            ],
        )

    def test_single_layer_has_no_overrides(self) -> None:
        self.assertEqual(lint_config(_layers(Layer("base", {"anything": 1})), "base"), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = _layers(
            Layer("base", {"z": {"password": "hunter2"}, "debug": "on"}),
            Layer("prod", {"a": {"secret": "hunter2"}, "debug": "yes"}, extends="base"),
        )
        schema = {"m.required": FieldSpec("str", required=True)}
        findings = lint_config(layers, "prod", schema)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [
                ("a.secret", SECRET_PLAINTEXT, "prod"),
                ("a.secret", UNUSED_OVERRIDE, "prod"),
                ("debug", PRODUCTION_DEBUG, "prod"),
                ("m.required", MISSING_REQUIRED, None),
                ("z.password", SECRET_PLAINTEXT, "base"),
            ],
        )
        self.assertEqual(findings, lint_config(layers, "prod", schema))

    def test_linter_propagates_cycles(self) -> None:
        layers = _layers(Layer("a", {}, extends="b"), Layer("b", {}, extends="a"))
        with self.assertRaises(InheritanceCycleError):
            lint_config(layers, "a")


if __name__ == "__main__":
    unittest.main()
