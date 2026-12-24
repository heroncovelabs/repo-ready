import unittest

from repo_ready.config_linter_l23_a04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_a04 import (
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnknownLayerError,
    UnresolvedVariableError,
    resolve_chain,
    resolve_config,
    validate_schema,
)


def standard_layers(**override_values: object) -> list[Layer]:
    """A base -> production -> hotfix chain used across tests."""
    return [
        Layer("base", {"app": {"name": "shop", "debug": True}, "db": {"host": "localhost", "port": 5432}}, kind="base"),
        Layer("production", {"app": {"debug": False}, "db": {"host": "${DB_HOST}"}}, extends="base"),
        Layer("hotfix", override_values or {"db": {"port": 6432}}, extends="production", kind="override"),
    ]


def summary(findings: list[LintFinding]) -> list[tuple[str, str, str, str | None]]:
    return [(f.path, f.rule, f.severity, f.layer) for f in findings]


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        layers = {layer.name: layer for layer in standard_layers()}
        self.assertEqual([layer.name for layer in resolve_chain(layers, "hotfix")], ["base", "production", "hotfix"])

    def test_deep_merge_and_provenance(self) -> None:
        config = resolve_config(standard_layers(), "hotfix", {"DB_HOST": "db.internal"})
        self.assertEqual(
            config.values,
            {"app": {"name": "shop", "debug": False}, "db": {"host": "db.internal", "port": 6432}},
        )
        self.assertEqual(
            config.provenance,
            {"app.debug": "production", "app.name": "base", "db.host": "production", "db.port": "hotfix"},
        )
        self.assertEqual(list(config.provenance), sorted(config.provenance))
        self.assertEqual(config.raw["db"]["host"], "${DB_HOST}")

    def test_replacing_subtree_drops_stale_provenance(self) -> None:
        layers = [
            Layer("base", {"cache": {"ttl": 60, "size": 10}, "tags": ["a"]}),
            Layer("env", {"cache": "disabled", "tags": ["b", "c"]}, extends="base"),
            Layer("over", {"cache": {"ttl": 5}}, extends="env"),
        ]
        config = resolve_config(layers, "over")
        self.assertEqual(config.values, {"cache": {"ttl": 5}, "tags": ["b", "c"]})
        self.assertEqual(config.provenance, {"cache.ttl": "over", "tags": "env"})

    def test_layers_are_not_mutated(self) -> None:
        layers = standard_layers()
        resolve_config(layers, "hotfix", {"DB_HOST": "x"})
        self.assertEqual(layers[0].values["db"], {"host": "localhost", "port": 5432})

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config([Layer("a", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_indirect_cycle_reports_path(self) -> None:
        layers = [
            Layer("override", {}, extends="env"),
            Layer("env", {}, extends="base"),
            Layer("base", {}, extends="env"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "override")
        self.assertEqual(ctx.exception.cycle, ("env", "base", "env"))
        self.assertIn("env -> base -> env", str(ctx.exception))

    def test_unknown_parent(self) -> None:
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_config([Layer("env", {}, extends="missing")], "env")
        self.assertEqual(ctx.exception.name, "missing")

    def test_invalid_layer_kind(self) -> None:
        with self.assertRaises(ValueError):
            Layer("x", {}, kind="staging")


class TestInterpolation(unittest.TestCase):
    def test_substitutes_in_strings_and_lists(self) -> None:
        layers = [Layer("base", {"url": "http://${HOST}:${PORT}/", "hosts": ["${HOST}", 3]})]
        config = resolve_config(layers, "base", {"HOST": "example", "PORT": 8080})
        self.assertEqual(config.values, {"url": "http://example:8080/", "hosts": ["example", 3]})

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(standard_layers(), "hotfix", {})
        self.assertEqual(ctx.exception.unresolved, (("db.host", "DB_HOST"),))
        self.assertIn("db.host", str(ctx.exception))

    def test_all_unresolved_reported_sorted(self) -> None:
        layers = [Layer("base", {"z": "${B}", "a": {"b": "${A} ${OK}"}, "l": ["${C}"]})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", {"OK": "1"})
        self.assertEqual(ctx.exception.unresolved, (("a.b", "A"), ("l[0]", "C"), ("z", "B")))

    def test_malformed_and_unterminated_placeholders(self) -> None:
        layers = [Layer("base", {"bad": "${not valid}", "open": "prefix ${HOST"})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", {"HOST": "h", "not valid": "x"})
        self.assertEqual(ctx.exception.unresolved, (("bad", "not valid"), ("open", "<unterminated>")))


class TestSchemaValidation(unittest.TestCase):
    def test_valid_values(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0, maximum=1),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "optional": FieldSpec("str"),
        }
        values = {"name": "x", "port": 80, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate_schema(values, schema), [])

    def test_each_rule(self) -> None:
        schema = {
            "a.name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "low": FieldSpec("float", minimum=0.5),
            "debug": FieldSpec("bool"),
            "count": FieldSpec("int"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "label": FieldSpec("str"),
        }
        values = {"port": 70000, "low": 0.1, "debug": "yes", "count": True, "level": "trace", "label": 5}
        self.assertEqual(
            [(v.path, v.rule) for v in validate_schema(values, schema)],
            [
                ("a.name", "required"),
                ("count", "type"),
                ("debug", "type"),
                ("label", "type"),
                ("level", "enum"),
                ("low", "range"),
                ("port", "range"),
            ],
        )

    def test_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLintRules(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        config = resolve_config(standard_layers(), "hotfix", {"DB_HOST": "db"})
        self.assertEqual(lint_config(config, "production"), [])

    def test_plaintext_secret_by_key_name(self) -> None:
        layers = [
            Layer("base", {"db": {"password": "hunter2", "api_key": "${API_KEY}", "token": ""}}, kind="base"),
        ]
        config = resolve_config(layers, "base", {"API_KEY": "from-env"})
        self.assertEqual(summary(lint_config(config, "dev")), [("db.password", "plaintext_secret", "error", "base")])

    def test_plaintext_secret_by_value_shape(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        layers = [
            Layer("base", {"cloud": {"id": "x"}}, kind="base"),
            Layer("env", {"cloud": {"id": access_key}}, extends="base"),
        ]
        config = resolve_config(layers, "env")
        self.assertEqual(summary(lint_config(config, "staging")), [("cloud.id", "plaintext_secret", "error", "env")])

    def test_production_debug(self) -> None:
        layers = [
            Layer("base", {"app": {"debug": False, "sql_debug": "true", "debugger_port": 1}}, kind="base"),
            Layer("prod", {"app": {"debug": True}}, extends="base"),
        ]
        config = resolve_config(layers, "prod")
        self.assertEqual(
            summary(lint_config(config, "Production")),
            [
                ("app.debug", "production_debug", "error", "prod"),
                ("app.sql_debug", "production_debug", "error", "base"),
            ],
        )
        self.assertEqual(lint_config(config, "staging"), [])

    def test_missing_required_and_invalid_value(self) -> None:
        schema = {
            "db.host": FieldSpec("str", required=True),
            "db.port": FieldSpec("int", maximum=1024),
        }
        layers = [Layer("base", {"db": {"port": 5432}}, kind="base")]
        config = resolve_config(layers, "base")
        self.assertEqual(
            summary(lint_config(config, "dev", schema)),
            [
                ("db.host", "missing_required", "error", None),
                ("db.port", "invalid_value", "error", "base"),
            ],
        )

    def test_unused_override_keys(self) -> None:
        schema = {"feature.beta": FieldSpec("bool")}
        layers = standard_layers(db={"port": 1, "hots": "typo"}, feature={"beta": True}, extra=1)
        config = resolve_config(layers, "hotfix", {"DB_HOST": "db"})
        self.assertEqual(
            summary(lint_config(config, "dev", schema)),
            [
                ("db.hots", "unused_override", "warning", "hotfix"),
                ("extra", "unused_override", "warning", "hotfix"),
            ],
        )

    def test_environment_layer_new_keys_are_not_unused_overrides(self) -> None:
        layers = [Layer("base", {"a": 1}, kind="base"), Layer("env", {"b": 2}, extends="base")]
        self.assertEqual(lint_config(resolve_config(layers, "env"), "dev"), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = [
            Layer("base", {"z": {"secret": "hunter2"}, "debug": True}, kind="base"),
            Layer("over", {"a": 1, "z": {"secret": "hunter3"}}, extends="base", kind="override"),
        ]
        config = resolve_config(layers, "over")
        schema = {"m.required": FieldSpec("str", required=True)}
        findings = lint_config(config, "prod", schema)
        self.assertEqual(
            summary(findings),
            [
                ("a", "unused_override", "warning", "over"),
                ("debug", "production_debug", "error", "base"),
                ("m.required", "missing_required", "error", None),
                ("z.secret", "plaintext_secret", "error", "over"),
            ],
        )
        self.assertEqual(findings, lint_config(resolve_config(layers, "over"), "prod", schema))


if __name__ == "__main__":
    unittest.main()
