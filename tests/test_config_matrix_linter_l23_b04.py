import dataclasses
import unittest

from repo_ready.config_linter_l23_b04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    LintFinding,
    is_debug_key,
    is_secret_key,
    lint_config,
    render_findings,
)
from repo_ready.config_resolver_l23_b04 import (
    ConfigLayer,
    FieldSpec,
    InheritanceCycleError,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    get_path,
    interpolate,
    resolve_chain,
    resolve_config,
    validate_config,
)


def _matrix():
    return [
        ConfigLayer(
            "base",
            {
                "app": {"name": "svc", "debug": False, "port": 8000},
                "db": {"host": "localhost", "pool": {"size": 5, "timeout": 30}},
                "tags": ["a"],
            },
        ),
        ConfigLayer(
            "production",
            {"db": {"host": "db.prod", "pool": {"size": 20}}, "tags": ["p"]},
            extends="base",
        ),
        ConfigLayer(
            "production-eu",
            {"db": {"pool": {"timeout": 60}}, "app": {"port": 9000}},
            extends="production",
        ),
    ]


class TestInheritance(unittest.TestCase):
    def test_chain_root_first(self) -> None:
        self.assertEqual(
            resolve_chain(_matrix(), "production-eu"),
            ("base", "production", "production-eu"),
        )

    def test_deep_merge_values(self) -> None:
        resolved = resolve_config(_matrix(), "production-eu")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "svc", "debug": False, "port": 9000},
                "db": {"host": "db.prod", "pool": {"size": 20, "timeout": 60}},
                "tags": ["p"],
            },
        )
        self.assertEqual(resolved.chain, ("base", "production", "production-eu"))

    def test_provenance_per_leaf(self) -> None:
        resolved = resolve_config(_matrix(), "production-eu")
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.port": "production-eu",
                "db.host": "production",
                "db.pool.size": "production",
                "db.pool.timeout": "production-eu",
                "tags": "production",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))
        self.assertEqual(resolved.layer_of("db.host"), "production")
        self.assertIsNone(resolved.layer_of("nope"))

    def test_mapping_replacing_scalar_resets_provenance(self) -> None:
        layers = [
            ConfigLayer("base", {"cache": {"ttl": 1, "size": 2}}),
            ConfigLayer("env", {"cache": "off"}, extends="base"),
            ConfigLayer("ovr", {"cache": {"ttl": 9}}, extends="env"),
        ]
        env = resolve_config(layers, "env")
        self.assertEqual(env.values, {"cache": "off"})
        self.assertEqual(env.provenance, {"cache": "env"})
        ovr = resolve_config(layers, "ovr")
        self.assertEqual(ovr.values, {"cache": {"ttl": 9}})
        self.assertEqual(ovr.provenance, {"cache.ttl": "ovr"})

    def test_empty_mapping_is_leaf(self) -> None:
        layers = [ConfigLayer("base", {"extra": {}})]
        self.assertEqual(resolve_config(layers, "base").provenance, {"extra": "base"})

    def test_layers_are_not_mutated(self) -> None:
        layers = _matrix()
        resolved = resolve_config(layers, "production-eu")
        resolved.values["db"]["pool"]["size"] = 0
        resolved.values["tags"].append("x")
        self.assertEqual(layers[1].values["db"]["pool"]["size"], 20)
        self.assertEqual(layers[1].values["tags"], ["p"])

    def test_mapping_input(self) -> None:
        layers = {layer.name: layer for layer in _matrix()}
        self.assertEqual(resolve_chain(layers, "production"), ("base", "production"))
        with self.assertRaises(ValueError):
            resolve_chain({"x": ConfigLayer("y", {})}, "x")

    def test_two_layer_cycle(self) -> None:
        layers = [
            ConfigLayer("a", {}, extends="b"),
            ConfigLayer("b", {}, extends="a"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain([ConfigLayer("a", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_from_tail(self) -> None:
        layers = [
            ConfigLayer("leaf", {}, extends="mid"),
            ConfigLayer("mid", {}, extends="loop1"),
            ConfigLayer("loop1", {}, extends="loop2"),
            ConfigLayer("loop2", {}, extends="loop1"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "leaf")
        self.assertEqual(ctx.exception.cycle, ("loop1", "loop2", "loop1"))
        self.assertIn("loop1 -> loop2 -> loop1", str(ctx.exception))

    def test_unknown_layers(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_chain(_matrix(), "staging")
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_chain([ConfigLayer("a", {}, extends="ghost")], "a")
        self.assertEqual((ctx.exception.name, ctx.exception.referenced_by), ("ghost", "a"))

    def test_duplicate_and_invalid_layers(self) -> None:
        with self.assertRaises(ValueError):
            resolve_chain([ConfigLayer("a", {}), ConfigLayer("a", {})], "a")
        with self.assertRaises(ValueError):
            ConfigLayer("a", {"x.y": 1})
        with self.assertRaises(ValueError):
            ConfigLayer("", {})
        with self.assertRaises(TypeError):
            ConfigLayer("a", [])  # type: ignore[arg-type]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ConfigLayer("a", {}).name = "b"  # type: ignore[misc]


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_lists(self) -> None:
        layers = [
            ConfigLayer(
                "base",
                {"db": {"url": "pg://${HOST}:${PORT}/x"}, "hosts": ["${HOST}"], "n": 3},
            )
        ]
        resolved = resolve_config(layers, "base", {"HOST": "h", "PORT": 5432})
        self.assertEqual(
            resolved.values, {"db": {"url": "pg://h:5432/x"}, "hosts": ["h"], "n": 3}
        )

    def test_bool_and_escape(self) -> None:
        self.assertEqual(
            interpolate({"a": "${F}", "b": "$${LITERAL}"}, {"F": True}),
            {"a": "true", "b": "${LITERAL}"},
        )

    def test_unresolved_fails_closed(self) -> None:
        layers = [ConfigLayer("base", {"z": "${B}", "a": {"k": "${A}-${B}"}, "l": ["${C}"]})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", {})
        self.assertEqual(
            ctx.exception.missing,
            (("a.k", "A"), ("a.k", "B"), ("l[0]", "C"), ("z", "B")),
        )

    def test_none_variables_counts_as_empty(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            resolve_config([ConfigLayer("base", {"a": "${X}"})], "base")
        with self.assertRaises(UnresolvedVariableError):
            interpolate({"a": "${X}"}, {"X": None})

    def test_malformed_reference(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${unterminated", "b": "${1bad}"}, {})
        self.assertEqual(
            ctx.exception.missing, (("a", "<malformed>"), ("b", "<malformed>"))
        )

    def test_skip_interpolation(self) -> None:
        resolved = resolve_config(
            [ConfigLayer("base", {"a": "${X}"})], "base", interpolate_values=False
        )
        self.assertEqual(resolved.values, {"a": "${X}"})


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "app.name": FieldSpec("str", required=True),
        "app.port": FieldSpec("int", minimum=1, maximum=65535),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.mode": FieldSpec("enum", choices=("fast", "safe")),
        "app.region": FieldSpec("str", required=True),
    }

    def test_valid_config(self) -> None:
        values = {
            "app": {
                "name": "svc",
                "port": 80,
                "ratio": 1,
                "debug": False,
                "mode": "safe",
                "region": "eu",
            }
        }
        self.assertEqual(validate_config(values, self.SCHEMA), [])

    def test_violations_sorted(self) -> None:
        values = {
            "app": {"name": 3, "port": 70000, "ratio": -0.5, "debug": "yes", "mode": "x"}
        }
        got = [(v.path, v.code) for v in validate_config(values, self.SCHEMA)]
        self.assertEqual(
            got,
            [
                ("app.debug", "type"),
                ("app.mode", "enum"),
                ("app.name", "type"),
                ("app.port", "range"),
                ("app.ratio", "range"),
                ("app.region", "required"),
            ],
        )

    def test_bool_is_not_int(self) -> None:
        got = validate_config({"n": True}, {"n": FieldSpec("int")})
        self.assertEqual(got, [SchemaViolation("n", "type", "")])
        got = validate_config({"n": True}, {"n": FieldSpec("float")})
        self.assertEqual([v.code for v in got], ["type"])
        got = validate_config({"n": 1}, {"n": FieldSpec("enum", choices=(True,))})
        self.assertEqual([v.code for v in got], ["enum"])

    def test_optional_absent_is_fine(self) -> None:
        self.assertEqual(validate_config({}, {"x": FieldSpec("int")}), [])

    def test_bad_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ValueError):
            FieldSpec("int", minimum=5, maximum=1)
        with self.assertRaises(ValueError):
            FieldSpec("str", choices=("a",))
        with self.assertRaises(TypeError):
            validate_config({}, {"x": "int"})  # type: ignore[dict-item]

    def test_helpers(self) -> None:
        values = {"a": {"b": {"c": 1}, "e": {}}, "d": 2}
        self.assertEqual(flatten(values), {"a.b.c": 1, "a.e": {}, "d": 2})
        self.assertEqual(get_path(values, "a.b.c"), 1)
        self.assertEqual(get_path(values, "a.x", "dflt"), "dflt")
        self.assertIsNone(get_path(values, "d.x"))


class TestLinter(unittest.TestCase):
    def test_key_classifiers(self) -> None:
        for key in ("password", "db.password", "apiKey", "API_KEY", "client_secret",
                    "auth_token", "privateKey", "aws.secret_access_key"):
            self.assertTrue(is_secret_key(key), key)
        for key in ("username", "tokenizer", "secretary", "host", "passport"):
            self.assertFalse(is_secret_key(key), key)
        for key in ("debug", "app.debug", "debugMode", "sql_debug", "DEBUG_ENABLED"):
            self.assertTrue(is_debug_key(key), key)
        for key in ("debugger", "log_level"):
            self.assertFalse(is_debug_key(key), key)

    def test_secret_plaintext_per_layer(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"password": "hunter2", "user": "app"}}),
            ConfigLayer("prod", {"db": {"password": "s3cret"}, "api_key": "${API_KEY}"},
                        extends="base"),
        ]
        findings = lint_config(layers, "prod", environment="staging")
        self.assertEqual(
            [(f.path, f.rule, f.layer, f.severity) for f in findings],
            [
                ("api_key", UNUSED_OVERRIDE, "prod", WARNING),
                ("db.password", SECRET_PLAINTEXT, "base", ERROR),
                ("db.password", SECRET_PLAINTEXT, "prod", ERROR),
            ],
        )

    def test_secret_ignores_references_and_empty(self) -> None:
        layers = [ConfigLayer("base", {"token": " ${T} ", "secret": "", "pwd": None})]
        self.assertEqual(lint_config(layers, "base"), [])

    def test_production_debug(self) -> None:
        layers = [
            ConfigLayer("base", {"app": {"debug": True}, "sql_debug": "on"}),
            ConfigLayer("production", {"web": {"debug_mode": 1}}, extends="base"),
        ]
        findings = lint_config(layers, "production",
                               schema={"web.debug_mode": FieldSpec("int")})
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [
                ("app.debug", PRODUCTION_DEBUG, "base"),
                ("sql_debug", PRODUCTION_DEBUG, "base"),
                ("web.debug_mode", PRODUCTION_DEBUG, "production"),
            ],
        )

    def test_production_debug_disabled_or_non_production(self) -> None:
        layers = [
            ConfigLayer("base", {"debug": True}),
            ConfigLayer("prod", {"debug": False}, extends="base"),
            ConfigLayer("dev", {}, extends="base"),
        ]
        self.assertEqual(lint_config(layers, "prod"), [])
        self.assertEqual(lint_config(layers, "dev"), [])
        findings = lint_config(layers, "dev", environment="PRODUCTION")
        self.assertEqual([(f.rule, f.layer) for f in findings], [(PRODUCTION_DEBUG, "base")])
        findings = lint_config(layers, "dev", environment="live",
                               production_environments=["live"])
        self.assertEqual([f.rule for f in findings], [PRODUCTION_DEBUG])

    def test_missing_required(self) -> None:
        layers = [ConfigLayer("base", {"app": {"name": "x"}})]
        schema = {
            "app.name": FieldSpec("str", required=True),
            "db.url": FieldSpec("str", required=True),
            "app.workers": FieldSpec("int", required=True),
        }
        findings = lint_config(layers, "base", schema)
        self.assertEqual(
            [(f.path, f.rule, f.layer, f.severity) for f in findings],
            [
                ("app.workers", MISSING_REQUIRED, None, ERROR),
                ("db.url", MISSING_REQUIRED, None, ERROR),
            ],
        )

    def test_schema_violation_attributed(self) -> None:
        layers = [
            ConfigLayer("base", {"port": 80, "url": "${URL}"}),
            ConfigLayer("env", {"port": "eighty"}, extends="base"),
        ]
        schema = {"port": FieldSpec("int"), "url": FieldSpec("int")}
        findings = lint_config(layers, "env", schema)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings], [("port", "schema-type", "env")]
        )

    def test_unused_override(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"host": "h", "pool": {"size": 1}}, "flag": 1}),
            ConfigLayer(
                "ovr",
                {
                    "db": {"host": "x", "hots": "typo", "pool": {"size": 2, "max": 9}},
                    "declared": 1,
                    "flag": {"nested": True},
                },
                extends="base",
            ),
        ]
        findings = lint_config(layers, "ovr", {"declared": FieldSpec("int")})
        self.assertEqual(
            [(f.path, f.rule, f.layer, f.severity) for f in findings],
            [
                ("db.hots", UNUSED_OVERRIDE, "ovr", WARNING),
                ("db.pool.max", UNUSED_OVERRIDE, "ovr", WARNING),
                ("flag.nested", UNUSED_OVERRIDE, "ovr", WARNING),
            ],
        )

    def test_unused_override_needs_parent(self) -> None:
        self.assertEqual(lint_config([ConfigLayer("base", {"anything": 1})], "base"), [])

    def test_deterministic_sorted_output(self) -> None:
        layers = [
            ConfigLayer("base", {"z_token": "plain", "debug": True, "a": 1}),
            ConfigLayer("prod", {"b": 2, "password": "p"}, extends="base"),
        ]
        schema = {"m": FieldSpec("str", required=True)}
        first = lint_config(layers, "prod", schema)
        second = lint_config(list(reversed(layers)), "prod", schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.rule) for f in first],
            [
                ("b", UNUSED_OVERRIDE),
                ("debug", PRODUCTION_DEBUG),
                ("m", MISSING_REQUIRED),
                ("password", SECRET_PLAINTEXT),
                ("password", UNUSED_OVERRIDE),
                ("z_token", SECRET_PLAINTEXT),
            ],
        )
        report = render_findings(reversed(first))
        self.assertEqual(report, render_findings(first))
        lines = report.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertTrue(lines[0].startswith("warning unused-override b [prod]: "))
        self.assertTrue(lines[2].startswith("error missing-required m [-]: "))
        self.assertEqual(render_findings([]), "")

    def test_cycle_propagates(self) -> None:
        layers = [ConfigLayer("a", {}, extends="b"), ConfigLayer("b", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError):
            lint_config(layers, "a")

    def test_finding_validation(self) -> None:
        with self.assertRaises(ValueError):
            LintFinding("a", "r", "fatal", "m")
        with self.assertRaises(ValueError):
            LintFinding("", "r", ERROR, "m")


if __name__ == "__main__":
    unittest.main()
