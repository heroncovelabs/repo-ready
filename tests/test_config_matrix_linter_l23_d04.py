import unittest

from repo_ready.config_linter_l23_d04 import (
    ERROR,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_d04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    interpolate,
    resolve_chain,
    resolve_config,
    validate_config,
)


def _layers() -> dict:
    return {
        "base": {
            "values": {
                "app": {"name": "shop", "debug": False},
                "db": {"host": "localhost", "port": 5432, "pool": {"size": 5}},
                "features": ["a"],
            }
        },
        "prod": {
            "extends": "base",
            "values": {"db": {"host": "db.internal", "pool": {"size": 20}}},
        },
        "prod-override": {
            "extends": "prod",
            "values": {"db": {"pool": {"size": 50}}, "features": ["b", "c"]},
        },
    }


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_to_target(self) -> None:
        self.assertEqual(
            resolve_chain(_layers(), "prod-override"), ("base", "prod", "prod-override")
        )

    def test_deep_merge_overrides_leaves_and_replaces_lists(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "shop", "debug": False},
                "db": {"host": "db.internal", "port": 5432, "pool": {"size": 50}},
                "features": ["b", "c"],
            },
        )

    def test_merge_does_not_mutate_layers(self) -> None:
        layers = _layers()
        resolve_config(layers, "prod-override")
        self.assertEqual(layers, _layers())

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain({"a": {"extends": "a"}}, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_loop(self) -> None:
        layers = {
            "x": {"extends": "a"},
            "a": {"extends": "b"},
            "b": {"extends": "c"},
            "c": {"extends": "a"},
        }
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "x")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_unknown_parent(self) -> None:
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_chain({"prod": {"extends": "base"}}, "prod")
        self.assertEqual(ctx.exception.name, "base")

    def test_dotted_key_rejected(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_config({"base": {"values": {"db.host": "x"}}}, "base")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_attributed_to_last_setting_layer(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "db.host": "prod",
                "db.pool.size": "prod-override",
                "db.port": "base",
                "features": "prod-override",
            },
        )

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = {
            "base": {"values": {"db": {"host": "h", "port": 1}}},
            "env": {"extends": "base", "values": {"db": "sqlite://"}},
            "over": {"extends": "env", "values": {"db": {"host": "h2"}}},
        }
        self.assertEqual(resolve_config(layers, "env").provenance, {"db": "env"})
        resolved = resolve_config(layers, "over")
        self.assertEqual(resolved.values, {"db": {"host": "h2"}})
        self.assertEqual(resolved.provenance, {"db.host": "over"})

    def test_layer_paths_record_own_leaves(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        self.assertEqual(
            resolved.layer_paths["prod-override"], ("db.pool.size", "features")
        )


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_list_values(self) -> None:
        layers = {
            "base": {
                "values": {
                    "db": {"url": "postgres://${HOST}:${PORT}/app"},
                    "hosts": ["${HOST}"],
                }
            }
        }
        resolved = resolve_config(layers, "base", {"HOST": "db", "PORT": 5432})
        self.assertEqual(resolved.values["db"]["url"], "postgres://db:5432/app")
        self.assertEqual(resolved.values["hosts"], ["db"])
        self.assertEqual(resolved.raw["db"]["url"], "postgres://${HOST}:${PORT}/app")

    def test_unresolved_variables_fail_closed_with_paths(self) -> None:
        layers = {"base": {"values": {"b": "${MISSING}", "a": ["${ALSO}", "${OK}"]}}}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", {"OK": "1"})
        self.assertEqual(
            ctx.exception.unresolved, (("a[0]", "ALSO"), ("b", "MISSING"))
        )

    def test_malformed_and_unclosed_references_fail(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${bad-name}", "b": "x ${OPEN"}, {"bad-name": "v"})
        self.assertEqual(ctx.exception.unresolved, (("a", "bad-name"), ("b", "OPEN")))

    def test_non_string_values_untouched(self) -> None:
        self.assertEqual(interpolate({"n": 3, "f": None}, {}), {"n": 3, "f": None})


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "name": FieldSpec("str", required=True),
        "port": FieldSpec("int", minimum=1, maximum=65535),
        "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("info", "warn")),
        "db.host": FieldSpec("str", required=True),
    }

    def test_valid_config_has_no_violations(self) -> None:
        values = {
            "name": "x",
            "port": 80,
            "ratio": 1,
            "debug": False,
            "level": "info",
            "db": {"host": "h"},
        }
        self.assertEqual(validate_config(values, self.SCHEMA), [])

    def test_violations_are_sorted_and_typed(self) -> None:
        values = {"port": 0, "ratio": "high", "debug": 1, "level": "trace"}
        self.assertEqual(
            [(v.path, v.code) for v in validate_config(values, self.SCHEMA)],
            [
                ("db.host", "required"),
                ("debug", "type"),
                ("level", "enum"),
                ("name", "required"),
                ("port", "range"),
                ("ratio", "type"),
            ],
        )

    def test_bool_is_not_an_int_and_max_bound(self) -> None:
        schema = {"port": FieldSpec("int", maximum=10)}
        self.assertEqual(validate_config({"port": True}, schema)[0].code, "type")
        self.assertEqual(
            validate_config({"port": 11}, schema),
            [SchemaViolation("port", "range", "11 is above maximum 10")],
        )

    def test_invalid_specs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ValueError):
            FieldSpec("int", minimum=5, maximum=1)


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        schema = {"features": FieldSpec("str")}
        self.assertEqual(lint_config(resolved, schema), [])

    def test_secret_key_with_plaintext_value(self) -> None:
        layers = {
            "base": {"values": {"db": {"password": "hunter2", "token_ttl": 60}}},
            "dev": {"extends": "base", "values": {"api_key": "${API_KEY}"}},
        }
        resolved = resolve_config(layers, "dev", {"API_KEY": "hunter2"})
        self.assertEqual(
            lint_config(resolved, {"api_key": FieldSpec("str")}),
            [
                Finding(
                    "secret-plaintext",
                    ERROR,
                    "db.password",
                    "base",
                    "secret-like key holds a plaintext value; use a ${VAR} reference instead",
                )
            ],
        )

    def test_secret_value_pattern_under_any_key(self) -> None:
        fake_key = "AKIA" + "ABCD" * 4
        layers = {"base": {"values": {"notes": ["ok", "id " + fake_key]}}}
        findings = lint_config(resolve_config(layers, "base"))
        self.assertEqual([(f.rule, f.path, f.layer) for f in findings],
                         [("secret-plaintext", "notes[1]", "base")])
        self.assertNotIn(fake_key, findings[0].message)

    def test_production_debug_flag(self) -> None:
        layers = _layers()
        layers["prod"]["values"]["app"] = {"debug": True}
        layers["prod-override"]["values"]["sql_debug"] = "${SQL_DEBUG}"
        resolved = resolve_config(layers, "prod-override", {"SQL_DEBUG": "yes"})
        findings = lint_config(resolved, {"sql_debug": FieldSpec("str")})
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [
                ("production-debug", ERROR, "app.debug", "prod"),
                ("production-debug", ERROR, "sql_debug", "prod-override"),
            ],
        )

    def test_debug_flag_allowed_outside_production(self) -> None:
        layers = {
            "base": {"values": {"debug": False}},
            "dev": {"extends": "base", "values": {"debug": True}},
        }
        self.assertEqual(lint_config(resolve_config(layers, "dev")), [])
        findings = lint_config(resolve_config(layers, "dev"), production_layers=("dev",))
        self.assertEqual([f.path for f in findings], ["debug"])

    def test_missing_required_key(self) -> None:
        resolved = resolve_config(_layers(), "prod")
        schema = {"db.user": FieldSpec("str", required=True), "db.port": FieldSpec("int")}
        findings = lint_config(resolved, schema)
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [("missing-required", ERROR, "db.user", None)],
        )

    def test_unused_override_key(self) -> None:
        layers = _layers()
        layers["prod-override"]["values"]["db"]["hots"] = "typo"
        layers["prod-override"]["values"]["cache"] = {"ttl": 30}
        resolved = resolve_config(layers, "prod-override")
        findings = lint_config(resolved, {"cache.ttl": FieldSpec("int")})
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [("unused-override", WARNING, "db.hots", "prod-override")],
        )

    def test_single_layer_has_no_override(self) -> None:
        resolved = resolve_config({"base": {"values": {"x": 1}}}, "base")
        self.assertEqual(lint_config(resolved), [])

    def test_findings_sorted_deterministically(self) -> None:
        layers = {
            "base": {"values": {"z_secret": "plain", "debug": True}},
            "prod": {"extends": "base", "values": {"extra": 1, "a_token": "plain"}},
        }
        schema = {"m.required": FieldSpec("str", required=True)}
        first = lint_config(resolve_config(layers, "prod"), schema)
        second = lint_config(resolve_config(layers, "prod"), schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in first],
            [
                (ERROR, "a_token", "secret-plaintext"),
                (ERROR, "debug", "production-debug"),
                (ERROR, "m.required", "missing-required"),
                (ERROR, "z_secret", "secret-plaintext"),
                (WARNING, "a_token", "unused-override"),
                (WARNING, "extra", "unused-override"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
