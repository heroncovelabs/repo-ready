import unittest

from repo_ready.config_linter_l23_c04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_c04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve_config,
    validate_schema,
)


def _stack(base=None, env=None, override=None):
    layers = [Layer("base", "base", base or {})]
    target = "base"
    if env is not None:
        layers.append(Layer("prod", "environment", env, extends="base"))
        target = "prod"
    if override is not None:
        layers.append(Layer("local", "override", override, extends=target))
        target = "local"
    return resolve_config(layers, target)


class TestInheritance(unittest.TestCase):
    def test_deep_merge_base_environment_override(self) -> None:
        resolved = _stack(
            base={"db": {"host": "localhost", "port": 5432}, "workers": 2},
            env={"db": {"host": "db.internal"}},
            override={"db": {"port": 6432}},
        )
        self.assertEqual(
            resolved.values,
            {"db": {"host": "db.internal", "port": 6432}, "workers": 2},
        )
        self.assertEqual([layer.name for layer in resolved.chain], ["base", "prod", "local"])

    def test_provenance_tracks_layer_of_each_leaf(self) -> None:
        resolved = _stack(
            base={"db": {"host": "localhost", "port": 5432}, "workers": 2},
            env={"db": {"host": "db.internal"}},
            override={"db": {"port": 6432}},
        )
        self.assertEqual(
            resolved.provenance,
            {"db.host": "prod", "db.port": "local", "workers": "base"},
        )

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        resolved = _stack(
            base={"cache": {"host": "a", "ttl": 5}},
            env={"cache": "disabled"},
        )
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "prod"})

    def test_mapping_replacing_scalar_and_lists_replace(self) -> None:
        resolved = _stack(
            base={"cache": "disabled", "hosts": ["a", "b"]},
            env={"cache": {"ttl": 5}, "hosts": ["c"]},
        )
        self.assertEqual(resolved.values, {"cache": {"ttl": 5}, "hosts": ["c"]})
        self.assertEqual(resolved.provenance, {"cache.ttl": "prod", "hosts": "prod"})

    def test_layer_values_are_not_mutated(self) -> None:
        base = {"db": {"host": "localhost"}, "hosts": ["a"]}
        resolved = _stack(base=base, env={"db": {"port": 1}})
        resolved.values["hosts"].append("b")
        self.assertEqual(base, {"db": {"host": "localhost"}, "hosts": ["a"]})

    def test_cycle_is_detected(self) -> None:
        layers = [
            Layer("a", "base", {}, extends="c"),
            Layer("b", "base", {}, extends="a"),
            Layer("c", "base", {}, extends="b"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "c", "b", "a"))
        self.assertIn("a -> c -> b -> a", str(ctx.exception))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config([Layer("a", "base", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_from_outside_reports_loop_only(self) -> None:
        layers = [
            Layer("x", "override", {}, extends="a"),
            Layer("a", "environment", {}, extends="b"),
            Layer("b", "environment", {}, extends="a"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "x")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_unknown_parent_and_duplicate_names_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "unknown layer"):
            resolve_config([Layer("a", "environment", {}, extends="missing")], "a")
        with self.assertRaisesRegex(ConfigResolutionError, "duplicate"):
            resolve_config([Layer("a", "base", {}), Layer("a", "base", {})], "a")

    def test_kinds_must_not_run_backwards(self) -> None:
        layers = [
            Layer("local", "override", {}),
            Layer("base", "base", {}, extends="local"),
        ]
        with self.assertRaisesRegex(ConfigResolutionError, "cannot extend"):
            resolve_config(layers, "base")

    def test_dotted_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "without dots"):
            _stack(base={"db.host": "x"})

    def test_flatten_returns_sorted_dotted_leaves(self) -> None:
        self.assertEqual(
            list(flatten({"b": {"y": 1, "x": 2}, "a": 3}).items()),
            [("a", 3), ("b.x", 2), ("b.y", 1)],
        )


class TestInterpolation(unittest.TestCase):
    def test_substitutes_variables_in_nested_strings_and_lists(self) -> None:
        values = {"db": {"url": "postgres://${HOST}:${PORT}/app"}, "hosts": ["${HOST}"], "n": 1}
        result = interpolate(values, {"HOST": "db", "PORT": "5432"})
        self.assertEqual(
            result, {"db": {"url": "postgres://db:5432/app"}, "hosts": ["db"], "n": 1}
        )
        self.assertEqual(values["db"]["url"], "postgres://${HOST}:${PORT}/app")

    def test_substitution_is_single_pass(self) -> None:
        self.assertEqual(interpolate({"a": "${X}"}, {"X": "${Y}"}), {"a": "${Y}"})

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        values = {"z": "${MISSING}", "db": {"url": "${HOST}/${NOPE}"}, "hosts": ["${GONE}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"HOST": "db"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("db.url", "${NOPE}"), ("hosts[0]", "${GONE}"), ("z", "${MISSING}")),
        )

    def test_malformed_and_unterminated_references_fail(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${1BAD}", "b": "${}", "c": "x${OPEN"}, {"1BAD": "v", "OPEN": "v"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("a", "${1BAD}"), ("b", "${}"), ("c", "${OPEN")),
        )


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "name": FieldSpec("str", required=True),
        "port": FieldSpec("int", minimum=1, maximum=65535),
        "ratio": FieldSpec("float", minimum=0, maximum=1),
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("info", "warn")),
        "db.host": FieldSpec("str", required=True),
    }

    def test_valid_config_has_no_violations(self) -> None:
        values = {
            "name": "app",
            "port": 8080,
            "ratio": 1,
            "debug": False,
            "level": "info",
            "db": {"host": "db"},
        }
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_reports_each_violation_sorted_by_path(self) -> None:
        values = {"port": 0, "ratio": 1.5, "debug": "yes", "level": "trace", "name": 3}
        violations = validate_schema(values, self.SCHEMA)
        self.assertEqual(
            [(v.path, v.code) for v in violations],
            [
                ("db.host", "required"),
                ("debug", "type"),
                ("level", "enum"),
                ("name", "type"),
                ("port", "range"),
                ("ratio", "range"),
            ],
        )

    def test_bool_is_not_a_number_and_enum_is_type_strict(self) -> None:
        schema = {"port": FieldSpec("int"), "mode": FieldSpec("enum", choices=(1, 2))}
        violations = validate_schema({"port": True, "mode": True}, schema)
        self.assertEqual([(v.path, v.code) for v in violations], [("mode", "enum"), ("port", "type")])

    def test_invalid_specs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ValueError):
            FieldSpec("int", minimum=5, maximum=1)


class TestLinter(unittest.TestCase):
    def test_secret_like_key_with_plaintext_value(self) -> None:
        resolved = _stack(base={"db": {"password": "hunter2", "user": "app"}})
        self.assertEqual(
            lint_config(resolved, environment="dev"),
            [
                Finding(
                    "db.password",
                    SECRET_PLAINTEXT,
                    ERROR,
                    "base",
                    "secret-like key holds a plaintext value; use a ${VAR} reference",
                )
            ],
        )

    def test_secret_references_and_non_strings_are_allowed(self) -> None:
        resolved = _stack(
            base={"api_key": "${API_KEY}", "token_ttl": 3600, "secret": ""},
        )
        self.assertEqual(lint_config(resolved, environment="dev"), [])

    def test_credential_shaped_values_are_flagged_under_any_key(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE" + " KEY-----\nabc"
        resolved = _stack(base={"aws": {"id": access_key}}, env={"tls": {"cert": pem}})
        findings = lint_config(resolved, environment="dev")
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [("aws.id", SECRET_PLAINTEXT, "base"), ("tls.cert", SECRET_PLAINTEXT, "prod")],
        )
        self.assertTrue(all(access_key not in f.message for f in findings))

    def test_production_debug_flags(self) -> None:
        resolved = _stack(
            base={"debug": False, "app": {"debug_sql": "true"}, "debugger_port": 1},
            env={"debug": True, "log": {"debug": "off"}},
        )
        findings = lint_config(resolved, environment="Production")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.debug_sql", PRODUCTION_DEBUG, ERROR, "base"),
                ("debug", PRODUCTION_DEBUG, ERROR, "prod"),
            ],
        )

    def test_debug_flags_allowed_outside_production(self) -> None:
        resolved = _stack(base={"debug": True})
        self.assertEqual(lint_config(resolved, environment="staging"), [])

    def test_missing_required_keys(self) -> None:
        schema = {"db.host": FieldSpec("str", required=True), "name": FieldSpec("str")}
        resolved = _stack(base={"db": {"port": 1}})
        self.assertEqual(
            lint_config(resolved, environment="dev", schema=schema),
            [Finding("db.host", MISSING_REQUIRED, ERROR, None, "required key is missing")],
        )

    def test_unused_override_keys(self) -> None:
        resolved = _stack(
            base={"db": {"host": "a"}, "cache": {"ttl": 1}},
            env={"workers": 4},
            override={"db": {"host": "b", "hots": "typo"}, "workers": 8, "cache": "off", "extra": 1},
        )
        findings = lint_config(resolved, environment="dev", schema={"extra": FieldSpec("int")})
        self.assertEqual(
            findings,
            [
                Finding(
                    "db.hots",
                    UNUSED_OVERRIDE,
                    WARNING,
                    "local",
                    "override key is not defined by any base or environment layer",
                )
            ],
        )

    def test_findings_are_deterministically_sorted(self) -> None:
        schema = {"a.required": FieldSpec("str", required=True)}
        resolved = _stack(
            base={"z": {"password": "hunter2"}, "debug": True},
            override={"m": {"token": "plain"}},
        )
        findings = lint_config(resolved, environment="prod", schema=schema)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [
                ("a.required", MISSING_REQUIRED, None),
                ("debug", PRODUCTION_DEBUG, "base"),
                ("m.token", SECRET_PLAINTEXT, "local"),
                ("m.token", UNUSED_OVERRIDE, "local"),
                ("z.password", SECRET_PLAINTEXT, "base"),
            ],
        )
        self.assertEqual(findings, lint_config(resolved, environment="prod", schema=schema))


if __name__ == "__main__":
    unittest.main()
