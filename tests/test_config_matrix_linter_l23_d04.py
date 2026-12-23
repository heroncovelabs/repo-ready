import unittest

from repo_ready.config_linter_l23_d04 import (
    ERROR,
    RULE_MISSING_REQUIRED,
    RULE_PRODUCTION_DEBUG,
    RULE_SECRET_PLAINTEXT,
    RULE_UNUSED_OVERRIDE,
    WARNING,
    LintFinding,
    lint_config,
)
from repo_ready.config_resolver_l23_d04 import (
    ConfigError,
    ConfigLayer,
    FieldSpec,
    InheritanceCycleError,
    InterpolationError,
    SchemaValidationError,
    SchemaViolation,
    UnknownLayerError,
    interpolate,
    merge_layers,
    resolve_chain,
    resolve_config,
    validate_config,
)


def _matrix() -> list[ConfigLayer]:
    return [
        ConfigLayer(
            "base",
            {
                "app": {"name": "shop", "debug": False, "workers": 2},
                "db": {"host": "localhost", "port": 5432, "pool": {"size": 5}},
                "tags": ["web"],
            },
        ),
        ConfigLayer(
            "production",
            {"db": {"host": "db.internal", "pool": {"size": 20}}, "tags": ["web", "prod"]},
            extends="base",
        ),
        ConfigLayer("production-override", {"app": {"workers": 8}}, extends="production"),
    ]


class TestInheritanceChain(unittest.TestCase):
    def test_chain_is_ordered_root_to_target(self) -> None:
        chain = resolve_chain(_matrix(), "production-override")
        self.assertEqual(chain, ("base", "production", "production-override"))

    def test_root_layer_chain(self) -> None:
        self.assertEqual(resolve_chain(_matrix(), "base"), ("base",))

    def test_self_cycle(self) -> None:
        layers = [ConfigLayer("a", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_loop(self) -> None:
        layers = [
            ConfigLayer("override", {}, extends="env"),
            ConfigLayer("env", {}, extends="base"),
            ConfigLayer("base", {}, extends="env"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            merge_layers(layers, "override")
        self.assertEqual(ctx.exception.cycle, ("env", "base", "env"))
        self.assertIn("env -> base -> env", str(ctx.exception))

    def test_cycle_is_config_error(self) -> None:
        layers = [ConfigLayer("a", {}, extends="b"), ConfigLayer("b", {}, extends="a")]
        with self.assertRaises(ConfigError):
            resolve_chain(layers, "a")

    def test_unknown_parent(self) -> None:
        layers = [ConfigLayer("env", {}, extends="missing")]
        with self.assertRaisesRegex(UnknownLayerError, "'missing'.*'env'"):
            resolve_chain(layers, "env")

    def test_unknown_target(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_chain(_matrix(), "staging")

    def test_duplicate_layer_names_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "duplicate"):
            resolve_chain([ConfigLayer("a", {}), ConfigLayer("a", {})], "a")


class TestDeepMergeProvenance(unittest.TestCase):
    def test_values_deep_merge(self) -> None:
        resolved = merge_layers(_matrix(), "production-override")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "shop", "debug": False, "workers": 8},
                "db": {"host": "db.internal", "port": 5432, "pool": {"size": 20}},
                "tags": ["web", "prod"],
            },
        )
        self.assertEqual(resolved.chain, ("base", "production", "production-override"))
        self.assertEqual(resolved.target, "production-override")

    def test_provenance_tracks_last_setter_per_leaf(self) -> None:
        resolved = merge_layers(_matrix(), "production-override")
        self.assertEqual(
            resolved.provenance,
            {
                "app.name": "base",
                "app.debug": "base",
                "app.workers": "production-override",
                "db.host": "production",
                "db.port": "base",
                "db.pool.size": "production",
                "tags": "production",
            },
        )

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"host": "h", "port": 1}}),
            ConfigLayer("env", {"db": "sqlite:///x"}, extends="base"),
        ]
        resolved = merge_layers(layers, "env")
        self.assertEqual(resolved.values, {"db": "sqlite:///x"})
        self.assertEqual(resolved.provenance, {"db": "env"})

    def test_mapping_replacing_scalar(self) -> None:
        layers = [
            ConfigLayer("base", {"db": "sqlite:///x"}),
            ConfigLayer("env", {"db": {"host": "h"}}, extends="base"),
        ]
        resolved = merge_layers(layers, "env")
        self.assertEqual(resolved.values, {"db": {"host": "h"}})
        self.assertEqual(resolved.provenance, {"db.host": "env"})

    def test_merge_does_not_mutate_layers(self) -> None:
        layers = _matrix()
        resolved = merge_layers(layers, "production-override")
        resolved.values["tags"].append("mutated")
        resolved.values["db"]["pool"]["size"] = 0
        self.assertEqual(layers[1].data["tags"], ["web", "prod"])
        self.assertEqual(layers[0].data["db"]["pool"]["size"], 5)

    def test_dotted_key_rejected(self) -> None:
        layers = [ConfigLayer("base", {"db.host": "h"})]
        with self.assertRaisesRegex(ConfigError, "invalid key"):
            merge_layers(layers, "base")


class TestInterpolation(unittest.TestCase):
    def test_substitutes_variables_in_strings_and_lists(self) -> None:
        values = {"db": {"url": "pg://${HOST}:${PORT}/app"}, "hosts": ["${HOST}"], "n": 3}
        result = interpolate(values, {"HOST": "db", "PORT": "5432"})
        self.assertEqual(result, {"db": {"url": "pg://db:5432/app"}, "hosts": ["db"], "n": 3})

    def test_unresolved_variable_fails_closed(self) -> None:
        values = {"db": {"url": "pg://${HOST}:${PORT}"}, "hosts": ["${EDGE}"]}
        with self.assertRaises(InterpolationError) as ctx:
            interpolate(values, {"HOST": "db"})
        self.assertEqual(ctx.exception.unresolved, (("db.url", "PORT"), ("hosts[0]", "EDGE")))
        self.assertIn("db.url: ${PORT}", str(ctx.exception))

    def test_resolve_config_interpolates_after_merge(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"password": "${DB_PASSWORD}"}}),
            ConfigLayer("env", {"db": {"host": "${DB_HOST}"}}, extends="base"),
        ]
        resolved = resolve_config(
            layers, "env", variables={"DB_PASSWORD": "hunter2", "DB_HOST": "db"}
        )
        self.assertEqual(resolved.values, {"db": {"password": "hunter2", "host": "db"}})
        self.assertEqual(resolved.provenance, {"db.password": "base", "db.host": "env"})

    def test_resolve_config_without_variables_fails_closed(self) -> None:
        layers = [ConfigLayer("base", {"db": {"host": "${DB_HOST}"}})]
        with self.assertRaises(InterpolationError):
            resolve_config(layers, "base")


class TestSchemaValidation(unittest.TestCase):
    def test_valid_config_has_no_violations(self) -> None:
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.workers": FieldSpec("int", minimum=1, maximum=16),
            "app.ratio": FieldSpec("float", minimum=0, maximum=1),
            "app.debug": FieldSpec("bool"),
            "app.mode": FieldSpec("enum", choices=("blue", "green")),
            "app.optional": FieldSpec("str"),
        }
        values = {
            "app": {"name": "shop", "workers": 4, "ratio": 1, "debug": False, "mode": "blue"}
        }
        self.assertEqual(validate_config(values, schema), ())

    def test_each_rule_reports_sorted_violations(self) -> None:
        schema = {
            "z.required": FieldSpec("str", required=True),
            "a.name": FieldSpec("str"),
            "a.count": FieldSpec("int"),
            "a.flag": FieldSpec("bool"),
            "a.ratio": FieldSpec("float"),
            "a.mode": FieldSpec("enum", choices=("blue", "green")),
            "a.low": FieldSpec("int", minimum=1),
            "a.high": FieldSpec("float", maximum=1.0),
        }
        values = {
            "a": {
                "name": 1,
                "count": True,
                "flag": "yes",
                "ratio": "0.5",
                "mode": "red",
                "low": 0,
                "high": 1.5,
            }
        }
        self.assertEqual(
            validate_config(values, schema),
            (
                SchemaViolation("a.count", "expected int, got bool"),
                SchemaViolation("a.flag", "expected bool, got str"),
                SchemaViolation("a.high", "value 1.5 is above maximum 1.0"),
                SchemaViolation("a.low", "value 0 is below minimum 1"),
                SchemaViolation("a.mode", "expected one of ['blue', 'green'], got 'red'"),
                SchemaViolation("a.name", "expected str, got int"),
                SchemaViolation("a.ratio", "expected float, got str"),
                SchemaViolation("z.required", "required key is missing"),
            ),
        )

    def test_resolve_config_raises_on_violations(self) -> None:
        layers = [ConfigLayer("base", {"port": "${PORT}"})]
        schema = {"port": FieldSpec("int", required=True), "host": FieldSpec("str", required=True)}
        with self.assertRaises(SchemaValidationError) as ctx:
            resolve_config(layers, "base", variables={"PORT": "80"}, schema=schema)
        self.assertEqual([v.path for v in ctx.exception.violations], ["host", "port"])

    def test_invalid_field_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", choices=("a",))
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ValueError):
            FieldSpec("int", minimum=5, maximum=1)


class TestLinter(unittest.TestCase):
    def test_clean_configuration_has_no_findings(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"password": "${DB_PASSWORD}"}, "debug": True}),
            ConfigLayer("dev", {"debug": True}, extends="base"),
        ]
        self.assertEqual(lint_config(layers, "dev"), ())

    def test_secret_like_key_with_plaintext(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"password": "hunter2", "user": "app"}}),
            ConfigLayer("env", {"service": {"api_key": "hunter2"}}, extends="base"),
        ]
        findings = lint_config(layers, "env", schema={"service.api_key": FieldSpec("str")})
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("db.password", RULE_SECRET_PLAINTEXT, ERROR, "base"),
                ("service.api_key", RULE_SECRET_PLAINTEXT, ERROR, "env"),
            ],
        )

    def test_secret_shadowed_in_ancestor_is_still_reported(self) -> None:
        layers = [
            ConfigLayer("base", {"token": "hunter2"}),
            ConfigLayer("env", {"token": "${TOKEN}"}, extends="base"),
        ]
        findings = lint_config(layers, "env")
        self.assertEqual([(f.path, f.layer) for f in findings], [("token", "base")])

    def test_secret_references_and_empty_values_are_allowed(self) -> None:
        layers = [
            ConfigLayer(
                "base",
                {"db_password": "", "client_secret": "${CLIENT_SECRET}", "token_ttl": 60},
            )
        ]
        self.assertEqual(lint_config(layers, "base"), ())

    def test_credential_shaped_values_under_any_key(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = [ConfigLayer("base", {"aws": {"id": aws_key}, "tls": {"cert": pem}})]
        findings = lint_config(layers, "base")
        self.assertEqual(
            [(f.path, f.rule, f.message) for f in findings],
            [
                ("aws.id", RULE_SECRET_PLAINTEXT, "value looks like a plaintext AWS access key id"),
                ("tls.cert", RULE_SECRET_PLAINTEXT, "value looks like a plaintext PEM private key"),
            ],
        )

    def test_production_debug_flag(self) -> None:
        layers = [
            ConfigLayer("base", {"app": {"debug": False, "sql_debug": "false"}}),
            ConfigLayer("prod", {"app": {"debug": True, "sql_debug": "yes"}}, extends="base"),
        ]
        findings = lint_config(layers, "prod")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.debug", RULE_PRODUCTION_DEBUG, ERROR, "prod"),
                ("app.sql_debug", RULE_PRODUCTION_DEBUG, ERROR, "prod"),
            ],
        )

    def test_debug_inherited_into_production_reports_origin_layer(self) -> None:
        layers = [
            ConfigLayer("base", {"debug": True}),
            ConfigLayer("production", {}, extends="base"),
            ConfigLayer("hotfix", {}, extends="production"),
        ]
        findings = lint_config(layers, "hotfix")
        self.assertEqual(
            findings,
            (
                LintFinding(
                    "debug",
                    RULE_PRODUCTION_DEBUG,
                    ERROR,
                    "base",
                    "debug flag 'debug' is enabled in a production configuration",
                ),
            ),
        )

    def test_debug_disabled_or_non_production(self) -> None:
        layers = [
            ConfigLayer("base", {"debug": True}),
            ConfigLayer("prod", {"debug": False}, extends="base"),
        ]
        self.assertEqual(lint_config(layers, "prod"), ())
        self.assertEqual(lint_config(layers, "base"), ())

    def test_explicit_production_flag(self) -> None:
        layers = [ConfigLayer("live", {"debug": "on"})]
        self.assertEqual(lint_config(layers, "live"), ())
        findings = lint_config(layers, "live", production=True)
        self.assertEqual([f.rule for f in findings], [RULE_PRODUCTION_DEBUG])
        no_findings = lint_config([ConfigLayer("prod", {"debug": True})], "prod", production=False)
        self.assertEqual(no_findings, ())

    def test_missing_required_keys(self) -> None:
        layers = [ConfigLayer("base", {"db": {"host": "h"}})]
        schema = {
            "db.host": FieldSpec("str", required=True),
            "db.port": FieldSpec("int", required=True),
            "app.name": FieldSpec("str", required=True),
            "app.optional": FieldSpec("str"),
        }
        findings = lint_config(layers, "base", schema=schema)
        message = "required key is not set by any layer"
        self.assertEqual(
            findings,
            (
                LintFinding("app.name", RULE_MISSING_REQUIRED, ERROR, None, message),
                LintFinding("db.port", RULE_MISSING_REQUIRED, ERROR, None, message),
            ),
        )

    def test_unused_override_keys(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"host": "h"}}),
            ConfigLayer("env", {"db": {"hots": "typo"}, "feature": True}, extends="base"),
            ConfigLayer("override", {"db": {"host": "x", "hots": "y"}, "extra": 1}, extends="env"),
        ]
        findings = lint_config(layers, "override")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("db.hots", RULE_UNUSED_OVERRIDE, WARNING, "env"),
                ("extra", RULE_UNUSED_OVERRIDE, WARNING, "override"),
                ("feature", RULE_UNUSED_OVERRIDE, WARNING, "env"),
            ],
        )

    def test_schema_declared_keys_are_not_unused(self) -> None:
        layers = [
            ConfigLayer("base", {}),
            ConfigLayer("env", {"feature": True}, extends="base"),
        ]
        schema = {"feature": FieldSpec("bool")}
        self.assertEqual(lint_config(layers, "env", schema=schema), ())

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = [
            ConfigLayer("base", {"zeta": {"password": "hunter2"}, "debug": True}),
            ConfigLayer(
                "production", {"alpha": 1, "zeta": {"password": "hunter2"}}, extends="base"
            ),
        ]
        schema = {"m.key": FieldSpec("str", required=True)}
        first = lint_config(layers, "production", schema=schema)
        second = lint_config(list(reversed(layers)), "production", schema=schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in first],
            [
                ("alpha", RULE_UNUSED_OVERRIDE, "production"),
                ("debug", RULE_PRODUCTION_DEBUG, "base"),
                ("m.key", RULE_MISSING_REQUIRED, None),
                ("zeta.password", RULE_SECRET_PLAINTEXT, "base"),
                ("zeta.password", RULE_SECRET_PLAINTEXT, "production"),
            ],
        )

    def test_linter_propagates_inheritance_cycles(self) -> None:
        layers = [ConfigLayer("a", {}, extends="b"), ConfigLayer("b", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError):
            lint_config(layers, "a")


if __name__ == "__main__":
    unittest.main()
