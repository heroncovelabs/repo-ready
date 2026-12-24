import unittest

from repo_ready.config_linter_l23_a04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    LintFinding,
    lint_config,
)
from repo_ready.config_resolver_l23_a04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaValidationError,
    UnknownLayerError,
    UnresolvedVariableError,
    interpolate,
    merge_layers,
    resolve_chain,
    resolve_config,
    validate_schema,
)


def standard_layers(override_data=None):
    return [
        Layer(
            "base",
            {
                "app": {"name": "shop", "debug": False, "workers": 2},
                "db": {"host": "localhost", "port": 5432, "options": ["a"]},
            },
        ),
        Layer("prod", {"db": {"host": "db.internal"}}, extends="base"),
        Layer(
            "prod-override",
            override_data if override_data is not None else {"app": {"workers": 8}},
            extends="prod",
        ),
    ]


class TestInheritanceChain(unittest.TestCase):
    def test_chain_runs_from_root_to_target(self):
        self.assertEqual(
            resolve_chain(standard_layers(), "prod-override"),
            ("base", "prod", "prod-override"),
        )

    def test_self_cycle_is_detected(self):
        layers = [Layer("a", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_loop(self):
        layers = [
            Layer("override", {}, extends="env"),
            Layer("env", {}, extends="base"),
            Layer("base", {}, extends="env"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            merge_layers(layers, "override")
        self.assertEqual(ctx.exception.cycle, ("env", "base", "env"))
        self.assertIn("env -> base -> env", str(ctx.exception))

    def test_unknown_parent_and_target(self):
        with self.assertRaises(UnknownLayerError):
            resolve_chain([Layer("env", {}, extends="missing")], "env")
        with self.assertRaises(UnknownLayerError):
            resolve_chain([], "env")

    def test_duplicate_layer_names_rejected(self):
        with self.assertRaises(ConfigError):
            resolve_chain([Layer("a", {}), Layer("a", {})], "a")

    def test_dotted_keys_rejected(self):
        with self.assertRaises(ConfigError):
            merge_layers([Layer("a", {"db.host": "x"})], "a")


class TestMergeAndProvenance(unittest.TestCase):
    def test_deep_merge_values(self):
        merged = merge_layers(standard_layers(), "prod-override")
        self.assertEqual(
            merged.values,
            {
                "app": {"name": "shop", "debug": False, "workers": 8},
                "db": {"host": "db.internal", "port": 5432, "options": ["a"]},
            },
        )

    def test_provenance_records_last_writer_per_leaf(self):
        merged = merge_layers(standard_layers(), "prod-override")
        self.assertEqual(
            merged.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.workers": "prod-override",
                "db.host": "prod",
                "db.options": "base",
                "db.port": "base",
            },
        )
        self.assertEqual(list(merged.provenance), sorted(merged.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self):
        layers = [
            Layer("base", {"cache": {"ttl": 5, "size": 10}}),
            Layer("env", {"cache": "off"}, extends="base"),
            Layer("override", {"cache": {"ttl": 1}}, extends="env"),
        ]
        env = merge_layers(layers, "env")
        self.assertEqual(env.values, {"cache": "off"})
        self.assertEqual(env.provenance, {"cache": "env"})
        override = merge_layers(layers, "override")
        self.assertEqual(override.values, {"cache": {"ttl": 1}})
        self.assertEqual(override.provenance, {"cache.ttl": "override"})

    def test_lists_are_replaced_and_inputs_not_mutated(self):
        base_data = {"hosts": ["a", "b"], "nested": {"x": 1}}
        layers = [
            Layer("base", base_data),
            Layer("env", {"hosts": ["c"], "nested": {"y": 2}}, extends="base"),
        ]
        merged = merge_layers(layers, "env")
        self.assertEqual(merged.values["hosts"], ["c"])
        merged.values["nested"]["x"] = 99
        self.assertEqual(base_data, {"hosts": ["a", "b"], "nested": {"x": 1}})


class TestInterpolation(unittest.TestCase):
    def test_embedded_and_whole_references(self):
        values = {
            "db": {"url": "postgres://${HOST}:${PORT}/app", "port": "${PORT}"},
            "hosts": ["${HOST}", "static"],
        }
        result = interpolate(values, {"HOST": "db", "PORT": 5432})
        self.assertEqual(
            result,
            {
                "db": {"url": "postgres://db:5432/app", "port": 5432},
                "hosts": ["db", "static"],
            },
        )

    def test_unresolved_variables_fail_closed_with_paths(self):
        values = {"db": {"url": "${HOST}/${NAME}"}, "hosts": ["${HOST}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"NAME": "app"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("db.url", "${HOST}"), ("hosts[0]", "${HOST}")),
        )

    def test_malformed_references_are_errors(self):
        for text in ("${}", "${1BAD}", "prefix ${OPEN", "${A-B}"):
            with self.subTest(text=text):
                with self.assertRaises(UnresolvedVariableError):
                    interpolate({"k": text}, {"OPEN": "x", "A": "y"})

    def test_resolve_config_interpolates_after_merge(self):
        layers = standard_layers({"db": {"user": "${DB_USER}"}})
        with self.assertRaises(UnresolvedVariableError):
            resolve_config(layers, "prod-override")
        resolved = resolve_config(
            layers, "prod-override", variables={"DB_USER": "svc"}
        )
        self.assertEqual(resolved.values["db"]["user"], "svc")
        self.assertEqual(resolved.provenance["db.user"], "prod-override")


class TestSchemaValidation(unittest.TestCase):
    schema = {
        "app.name": FieldSpec("str", required=True),
        "app.workers": FieldSpec("int", minimum=1, maximum=16),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.level": FieldSpec("enum", choices=("info", "warn")),
        "app.region": FieldSpec("str", required=True),
    }

    def test_valid_values_pass(self):
        values = {
            "app": {
                "name": "shop",
                "workers": 4,
                "ratio": 1,
                "debug": True,
                "level": "info",
                "region": "eu",
            }
        }
        self.assertEqual(validate_schema(values, self.schema), ())

    def test_each_check_reports_a_violation(self):
        values = {
            "app": {
                "name": 3,
                "workers": 32,
                "ratio": True,
                "debug": "yes",
                "level": "trace",
            }
        }
        violations = validate_schema(values, self.schema)
        self.assertEqual(
            [(v.path, v.code) for v in violations],
            [
                ("app.debug", "type"),
                ("app.level", "enum"),
                ("app.name", "type"),
                ("app.ratio", "type"),
                ("app.region", "required"),
                ("app.workers", "range"),
            ],
        )

    def test_range_lower_bound_and_bool_is_not_int(self):
        self.assertEqual(
            [v.code for v in validate_schema({"app": {"workers": 0}}, self.schema)
             if v.path == "app.workers"],
            ["range"],
        )
        self.assertEqual(
            [v.code for v in validate_schema({"app": {"workers": True}}, self.schema)
             if v.path == "app.workers"],
            ["type"],
        )

    def test_invalid_specs_rejected(self):
        with self.assertRaises(ConfigError):
            FieldSpec("list")
        with self.assertRaises(ConfigError):
            FieldSpec("enum")
        with self.assertRaises(ConfigError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ConfigError):
            FieldSpec("int", minimum=5, maximum=1)

    def test_resolve_config_fails_closed_on_schema_violation(self):
        layers = [Layer("base", {"port": "${PORT}"})]
        schema = {"port": FieldSpec("int", required=True, maximum=65535)}
        resolved = resolve_config(
            layers, "base", variables={"PORT": 8080}, schema=schema
        )
        self.assertEqual(resolved.values, {"port": 8080})
        with self.assertRaises(SchemaValidationError) as ctx:
            resolve_config(layers, "base", variables={"PORT": "8080"}, schema=schema)
        self.assertEqual(ctx.exception.violations[0].code, "type")


class TestPolicyLinter(unittest.TestCase):
    def rules(self, report, rule):
        return [f for f in report.findings if f.rule == rule]

    def test_clean_chain_has_no_findings(self):
        report = lint_config(standard_layers(), "prod-override")
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.chain, ("base", "prod", "prod-override"))

    def test_secret_like_key_with_plaintext_value(self):
        layers = standard_layers(
            {"db": {"password": "hunter2", "api_token": "${API_TOKEN}"}}
        )
        report = lint_config(layers, "prod-override", schema={
            "db.password": FieldSpec("str"),
            "db.api_token": FieldSpec("str"),
        })
        self.assertEqual(
            self.rules(report, SECRET_PLAINTEXT),
            [
                LintFinding(
                    SECRET_PLAINTEXT,
                    ERROR,
                    "db.password",
                    "prod-override",
                    "secret-like key holds a plaintext value; use a ${VAR} reference",
                )
            ],
        )
        self.assertFalse(report.ok)

    def test_secret_shaped_values_under_innocent_keys(self):
        access_key = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = [Layer("base", {"cloud": {"id": access_key, "blob": pem}})]
        report = lint_config(layers, "base")
        self.assertEqual(
            [(f.path, f.layer, f.message) for f in report.findings],
            [
                ("cloud.blob", "base", "value looks like a private key"),
                ("cloud.id", "base", "value looks like an AWS access key id"),
            ],
        )

    def test_production_debug_flag(self):
        layers = standard_layers({"app": {"debug": True, "sql_debug": "on"}})
        report = lint_config(
            layers, "prod-override", schema={"app.sql_debug": FieldSpec("str")}
        )
        self.assertEqual(
            [(f.path, f.layer, f.severity) for f in self.rules(report, PRODUCTION_DEBUG)],
            [("app.debug", "prod-override", ERROR), ("app.sql_debug", "prod-override", ERROR)],
        )

    def test_debug_flag_outside_production_is_allowed(self):
        layers = [
            Layer("base", {"debug": True}),
            Layer("staging", {"debug": True}, extends="base"),
        ]
        self.assertEqual(self.rules(lint_config(layers, "staging"), PRODUCTION_DEBUG), [])
        forced = lint_config(layers, "staging", production=True)
        self.assertEqual(
            [(f.path, f.layer) for f in self.rules(forced, PRODUCTION_DEBUG)],
            [("debug", "staging")],
        )
        prod_off = lint_config(standard_layers({"app": {"debug": True}}), "prod-override",
                               production=False)
        self.assertEqual(self.rules(prod_off, PRODUCTION_DEBUG), [])

    def test_missing_required_keys(self):
        schema = {
            "app.name": FieldSpec("str", required=True),
            "db.user": FieldSpec("str", required=True),
            "app.region": FieldSpec("str", required=True),
            "app.zone": FieldSpec("str"),
        }
        report = lint_config(standard_layers(), "prod-override", schema=schema)
        self.assertEqual(
            self.rules(report, MISSING_REQUIRED),
            [
                LintFinding(MISSING_REQUIRED, ERROR, "app.region", None, "required key is missing"),
                LintFinding(MISSING_REQUIRED, ERROR, "db.user", None, "required key is missing"),
            ],
        )

    def test_unused_override_keys(self):
        layers = standard_layers(
            {"app": {"wrokers": 4, "name": "shop", "workers": 3}, "db": {"pool": 5}}
        )
        report = lint_config(layers, "prod-override", schema={"db.pool": FieldSpec("int")})
        self.assertEqual(
            [(f.path, f.layer, f.severity, f.message) for f in self.rules(report, UNUSED_OVERRIDE)],
            [
                ("app.name", "prod-override", WARNING,
                 "override repeats the inherited value and has no effect"),
                ("app.wrokers", "prod-override", WARNING,
                 "override key is not defined by any parent layer or the schema"),
            ],
        )
        self.assertTrue(report.ok)

    def test_single_layer_has_no_unused_overrides(self):
        report = lint_config([Layer("base", {"anything": 1})], "base")
        self.assertEqual(report.findings, ())

    def test_findings_are_sorted_and_deterministic(self):
        layers = standard_layers(
            {"zeta": {"secret": "hunter2"}, "app": {"debug": 1, "token": "hunter2"}}
        )
        schema = {"aaa.required": FieldSpec("str", required=True)}
        first = lint_config(layers, "prod-override", schema=schema)
        second = lint_config(list(reversed(layers)), "prod-override", schema=schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.rule) for f in first.findings],
            [
                ("aaa.required", MISSING_REQUIRED),
                ("app.debug", PRODUCTION_DEBUG),
                ("app.token", SECRET_PLAINTEXT),
                ("app.token", UNUSED_OVERRIDE),
                ("zeta.secret", SECRET_PLAINTEXT),
                ("zeta.secret", UNUSED_OVERRIDE),
            ],
        )
        payload = first.to_dict()
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["chain"], ["base", "prod", "prod-override"])
        self.assertEqual(
            set(payload["findings"][0]), {"rule", "severity", "path", "layer", "message"}
        )

    def test_lint_propagates_cycle_errors(self):
        with self.assertRaises(InheritanceCycleError):
            lint_config([Layer("a", {}, extends="b"), Layer("b", {}, extends="a")], "a")


if __name__ == "__main__":
    unittest.main()
