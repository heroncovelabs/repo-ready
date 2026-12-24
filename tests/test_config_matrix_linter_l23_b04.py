import unittest

from repo_ready.config_linter_l23_b04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnresolvedVariableError,
    inheritance_chain,
    interpolate,
    merge_layers,
    resolve_config,
    validate_schema,
)

BASE = Layer("base", {"app": {"name": "shop", "port": 8000, "debug": False}, "db": {"host": "localhost", "pool": 5}})
STAGING = Layer("staging", {"db": {"host": "staging-db"}, "app": {"debug": True}}, extends="base")
PRODUCTION = Layer("production", {"db": {"host": "prod-db", "pool": 20}}, extends="base")
LAYERS = [BASE, STAGING, PRODUCTION]


def summary(findings: list[LintFinding]) -> list[tuple[str, str, str | None]]:
    """Map findings to ``(path, rule, layer)`` triples for compact assertions."""
    return [(f.path, f.rule, f.layer) for f in findings]


class TestInheritance(unittest.TestCase):
    def test_chain_is_base_first(self) -> None:
        names = [layer.name for layer in inheritance_chain(LAYERS, "production")]
        self.assertEqual(names, ["base", "production"])

    def test_deep_merge_and_provenance(self) -> None:
        override = Layer("override", {"app": {"port": 9000}})
        resolved = resolve_config(LAYERS, "staging", override=override)
        self.assertEqual(resolved.chain, ("base", "staging", "override"))
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "port": 9000, "debug": True}, "db": {"host": "staging-db", "pool": 5}},
        )
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "staging",
                "app.name": "base",
                "app.port": "override",
                "db.host": "staging",
                "db.pool": "base",
            },
        )

    def test_scalar_replacing_subtree_drops_nested_provenance(self) -> None:
        layers = [Layer("base", {"cache": {"ttl": 60, "size": 10}}), Layer("env", {"cache": "off"}, extends="base")]
        values, provenance = merge_layers(inheritance_chain(layers, "env"))
        self.assertEqual(values, {"cache": "off"})
        self.assertEqual(provenance, {"cache": "env"})

    def test_mapping_replacing_scalar(self) -> None:
        layers = [Layer("base", {"cache": "off"}), Layer("env", {"cache": {"ttl": 60}}, extends="base")]
        _, provenance = merge_layers(inheritance_chain(layers, "env"))
        self.assertEqual(provenance, {"cache.ttl": "env"})

    def test_lists_replace_rather_than_merge(self) -> None:
        layers = [Layer("base", {"hosts": ["a", "b"]}), Layer("env", {"hosts": ["c"]}, extends="base")]
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"hosts": ["c"]})
        self.assertEqual(resolved.provenance, {"hosts": "env"})

    def test_layers_are_not_mutated(self) -> None:
        resolve_config(LAYERS, "staging")
        self.assertEqual(BASE.values["db"], {"host": "localhost", "pool": 5})

    def test_two_layer_cycle(self) -> None:
        layers = [Layer("a", {}, extends="b"), Layer("b", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_self_cycle_and_cycle_below_target(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain([Layer("a", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))
        layers = [Layer("top", {}, extends="x"), Layer("x", {}, extends="y"), Layer("y", {}, extends="x")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))

    def test_unknown_and_duplicate_layers(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown layer 'missing' \\(extended by 'env'\\)"):
            inheritance_chain([Layer("env", {}, extends="missing")], "env")
        with self.assertRaisesRegex(ConfigError, "duplicate layer 'base'"):
            inheritance_chain([BASE, BASE], "base")


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_list_values(self) -> None:
        values = {"db": {"url": "postgres://${USER}@${HOST}/app"}, "hosts": ["${HOST}"], "port": 5432}
        result = interpolate(values, {"USER": "svc", "HOST": "db1"})
        self.assertEqual(result, {"db": {"url": "postgres://svc@db1/app"}, "hosts": ["db1"], "port": 5432})

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        layers = [Layer("base", {"b": "${MISSING_B}", "a": {"x": "${MISSING_A}-${OK}"}})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", variables={"OK": "1"})
        self.assertEqual(ctx.exception.missing, (("a.x", "${MISSING_A}"), ("b", "${MISSING_B}")))

    def test_missing_variables_mapping_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            resolve_config([Layer("base", {"k": "${X}"})], "base")

    def test_malformed_references_are_errors(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${}", "b": "${not valid}", "c": "${OPEN", "d": ["${X}", "${Y}"]}, {"X": "1"})
        self.assertEqual(
            ctx.exception.missing,
            (("a", "${}"), ("b", "${not valid}"), ("c", "${OPEN"), ("d[1]", "${Y}")),
        )

    def test_substituted_value_is_not_reexpanded(self) -> None:
        self.assertEqual(interpolate({"a": "${X}"}, {"X": "${Y}"}), {"a": "${Y}"})

    def test_resolved_config_keeps_raw_values(self) -> None:
        resolved = resolve_config([Layer("base", {"k": "${X}"})], "base", variables={"X": "v"})
        self.assertEqual(resolved.raw, {"k": "${X}"})
        self.assertEqual(resolved.values, {"k": "v"})


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "app.name": FieldSpec("str", required=True),
        "app.port": FieldSpec("int", minimum=1, maximum=65535),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.level": FieldSpec("enum", choices=("info", "debug")),
        "app.region": FieldSpec("str", required=True),
    }

    def test_valid_values(self) -> None:
        values = {"app": {"name": "x", "port": 80, "ratio": 1, "debug": False, "level": "info", "region": "eu"}}
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_optional_keys_may_be_absent(self) -> None:
        self.assertEqual(validate_schema({"app": {"name": "x", "region": "eu"}}, self.SCHEMA), [])

    def test_violations_are_sorted(self) -> None:
        values = {"app": {"name": 3, "port": 70000, "ratio": True, "debug": "yes", "level": "trace"}}
        result = [(v.path, v.code) for v in validate_schema(values, self.SCHEMA)]
        self.assertEqual(
            result,
            [
                ("app.debug", "type"),
                ("app.level", "enum"),
                ("app.name", "type"),
                ("app.port", "range"),
                ("app.ratio", "type"),
                ("app.region", "required"),
            ],
        )

    def test_strict_types(self) -> None:
        schema = {"n": FieldSpec("int", minimum=0)}
        self.assertEqual([v.code for v in validate_schema({"n": "8"}, schema)], ["type"])
        self.assertEqual([v.code for v in validate_schema({"n": True}, schema)], ["type"])
        self.assertEqual([v.code for v in validate_schema({"n": -1}, schema)], ["range"])
        self.assertEqual([v.code for v in validate_schema({"n": 2.5}, schema)], ["type"])

    def test_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        self.assertEqual(lint_config(LAYERS, "production"), [])

    def test_plaintext_secret_key(self) -> None:
        layers = [Layer("base", {"db": {"password": "hunter2", "api_key": "${API_KEY}", "token": ""}})]
        findings = lint_config(layers, "base")
        self.assertEqual(summary(findings), [("db.password", "secret-plaintext", "base")])
        self.assertEqual(findings[0].severity, "error")

    def test_credential_shaped_values_under_any_key(self) -> None:
        aws = "AKIA" + "ABCD" * 4
        github = "ghp" + "_" + "a1B2" * 9
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = [Layer("base", {"notes": aws, "hooks": ["ok", github], "tls": {"cert": pem}})]
        self.assertEqual(
            summary(lint_config(layers, "base")),
            [
                ("hooks", "secret-plaintext", "base"),
                ("notes", "secret-plaintext", "base"),
                ("tls.cert", "secret-plaintext", "base"),
            ],
        )

    def test_secret_provenance_names_the_setting_layer(self) -> None:
        layers = [Layer("base", {"auth": {"secret": "${S}"}}), Layer("dev", {"auth": {"secret": "hunter2"}}, extends="base")]
        self.assertEqual(summary(lint_config(layers, "dev")), [("auth.secret", "secret-plaintext", "dev")])

    def test_production_debug_flags(self) -> None:
        layers = [
            Layer("base", {"app": {"debug": False}, "sql_debug": "on", "debug_level": "info"}),
            Layer("production", {"app": {"debug": True}}, extends="base"),
        ]
        findings = lint_config(layers, "production")
        self.assertEqual(
            summary(findings),
            [("app.debug", "production-debug", "production"), ("sql_debug", "production-debug", "base")],
        )

    def test_debug_allowed_outside_production(self) -> None:
        self.assertEqual(lint_config(LAYERS, "staging"), [])
        self.assertEqual(summary(lint_config(LAYERS, "staging", production=True)), [
            ("app.debug", "production-debug", "staging"),
        ])

    def test_debug_flag_from_override_in_production(self) -> None:
        override = Layer("hotfix", {"app": {"debug": 1}})
        self.assertEqual(
            summary(lint_config(LAYERS, "production", override=override)),
            [("app.debug", "production-debug", "hotfix")],
        )

    def test_missing_required_keys(self) -> None:
        schema = {"app.name": FieldSpec("str", required=True), "app.region": FieldSpec("str", required=True)}
        findings = lint_config(LAYERS, "production", schema=schema)
        self.assertEqual(summary(findings), [("app.region", "missing-required", None)])

    def test_required_key_set_by_override_is_satisfied(self) -> None:
        schema = {"app.region": FieldSpec("str", required=True)}
        override = Layer("local", {"app": {"region": "eu"}})
        self.assertEqual(lint_config(LAYERS, "production", override=override, schema=schema), [])

    def test_unused_override_keys(self) -> None:
        override = Layer("local", {"app": {"port": 9000, "prot": 9001}, "region": "eu", "extra": {"x": 1}})
        schema = {"region": FieldSpec("str")}
        findings = lint_config(LAYERS, "production", override=override, schema=schema)
        self.assertEqual(
            summary(findings),
            [("app.prot", "unused-override", "local"), ("extra.x", "unused-override", "local")],
        )
        self.assertEqual({f.severity for f in findings}, {"warning"})

    def test_findings_sorted_errors_first_then_path(self) -> None:
        layers = [
            Layer("base", {"z_token": "hunter2", "debug": False}),
            Layer("prod", {"debug": "true"}, extends="base"),
        ]
        override = Layer("local", {"a_typo": 1})
        schema = {"m.required": FieldSpec("str", required=True)}
        findings = lint_config(layers, "prod", override=override, schema=schema)
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in findings],
            [
                ("error", "debug", "production-debug"),
                ("error", "m.required", "missing-required"),
                ("error", "z_token", "secret-plaintext"),
                ("warning", "a_typo", "unused-override"),
            ],
        )
        self.assertEqual(findings, lint_config(list(reversed(layers)), "prod", override=override, schema=schema))
        self.assertEqual(findings[0].to_dict()["layer"], "prod")

    def test_linter_propagates_cycles(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            lint_config([Layer("a", {}, extends="b"), Layer("b", {}, extends="a")], "a")


if __name__ == "__main__":
    unittest.main()
