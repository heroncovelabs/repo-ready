import pytest

from repo_ready.config_linter_l23_b04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    InheritanceCycleError,
    Layer,
    SchemaField,
    UnresolvedVariableError,
    inheritance_chain,
    interpolate,
    resolve,
    validate,
)


def _layers() -> dict[str, Layer]:
    return {
        "base": Layer("base", {"app": {"name": "svc", "debug": False}, "db": {"host": "localhost", "port": 5432}}),
        "production": Layer("production", {"db": {"host": "db.internal"}}, extends="base"),
        "production-eu": Layer("production-eu", {"db": {"port": 6432}}, extends="production"),
    }


# --- inheritance -----------------------------------------------------------


def test_chain_runs_root_first() -> None:
    assert inheritance_chain(_layers(), "production-eu") == ["base", "production", "production-eu"]


def test_cycle_detected_with_path() -> None:
    layers = {
        "a": Layer("a", {}, extends="b"),
        "b": Layer("b", {}, extends="c"),
        "c": Layer("c", {}, extends="a"),
    }
    with pytest.raises(InheritanceCycleError) as excinfo:
        resolve(layers, "a")
    assert excinfo.value.cycle == ["a", "b", "c", "a"]
    assert "a -> b -> c -> a" in str(excinfo.value)


def test_self_cycle_detected() -> None:
    with pytest.raises(InheritanceCycleError) as excinfo:
        resolve([Layer("loop", {}, extends="loop")], "loop")
    assert excinfo.value.cycle == ["loop", "loop"]


def test_unknown_parent_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown layer 'ghost'"):
        resolve([Layer("env", {}, extends="ghost")], "env")


def test_deep_merge_and_provenance() -> None:
    resolved = resolve(_layers(), "production-eu")
    assert resolved.values == {"app": {"name": "svc", "debug": False}, "db": {"host": "db.internal", "port": 6432}}
    assert resolved.provenance == {
        "app.debug": "base",
        "app.name": "base",
        "db.host": "production",
        "db.port": "production-eu",
    }
    assert list(resolved.provenance) == sorted(resolved.provenance)


def test_scalar_replacing_subtree_drops_stale_provenance() -> None:
    layers = [
        Layer("base", {"cache": {"ttl": 30, "size": 10}, "tags": ["a"]}),
        Layer("env", {"cache": "off", "tags": ["b", "c"]}, extends="base"),
    ]
    resolved = resolve(layers, "env")
    assert resolved.values == {"cache": "off", "tags": ["b", "c"]}
    assert resolved.provenance == {"cache": "env", "tags": "env"}


def test_mapping_replacing_scalar_tracks_new_leaves() -> None:
    layers = [Layer("base", {"cache": "off"}), Layer("env", {"cache": {"ttl": 5}}, extends="base")]
    resolved = resolve(layers, "env")
    assert resolved.values == {"cache": {"ttl": 5}}
    assert resolved.provenance == {"cache.ttl": "env"}


def test_resolve_does_not_mutate_layers() -> None:
    layers = _layers()
    resolve(layers, "production-eu")
    assert layers["base"].values["db"] == {"host": "localhost", "port": 5432}


# --- interpolation ---------------------------------------------------------


def test_interpolation_substitutes_nested_values() -> None:
    values = {"db": {"url": "postgres://${DB_HOST}:${DB_PORT}/app"}, "hosts": ["${DB_HOST}"], "port": 1}
    result = interpolate(values, {"DB_HOST": "db", "DB_PORT": 5432})
    assert result == {"db": {"url": "postgres://db:5432/app"}, "hosts": ["db"], "port": 1}


def test_unresolved_variables_fail_closed() -> None:
    values = {"db": {"url": "${DB_HOST}:${DB_PORT}"}, "hosts": ["${EDGE}"], "name": "${APP}"}
    with pytest.raises(UnresolvedVariableError) as excinfo:
        interpolate(values, {"APP": "svc"})
    assert excinfo.value.unresolved == {"db.url": ["DB_HOST", "DB_PORT"], "hosts.0": ["EDGE"]}
    assert "db.url: DB_HOST, DB_PORT" in str(excinfo.value)


# --- schema validation -----------------------------------------------------


def test_schema_accepts_valid_values() -> None:
    schema = {
        "name": SchemaField("str", required=True),
        "workers": SchemaField("int", minimum=1, maximum=8),
        "ratio": SchemaField("float", minimum=0, maximum=1),
        "debug": SchemaField("bool"),
        "level": SchemaField("enum", choices=("info", "warn")),
        "optional": SchemaField("str"),
    }
    values = {"name": "svc", "workers": 4, "ratio": 1, "debug": False, "level": "info"}
    assert validate(values, schema) == []


def test_schema_reports_each_violation_sorted() -> None:
    schema = {
        "z.name": SchemaField("str", required=True),
        "workers": SchemaField("int", minimum=1, maximum=8),
        "ratio": SchemaField("float", maximum=1.0),
        "count": SchemaField("int"),
        "debug": SchemaField("bool"),
        "level": SchemaField("enum", choices=("info", "warn")),
        "label": SchemaField("str"),
    }
    values = {"workers": 0, "ratio": 2.5, "count": True, "debug": "yes", "level": "trace", "label": 3}
    codes = [(v.path, v.code) for v in validate(values, schema)]
    assert codes == [
        ("count", "type"),
        ("debug", "type"),
        ("label", "type"),
        ("level", "enum"),
        ("ratio", "range"),
        ("workers", "range"),
        ("z.name", "missing"),
    ]


def test_schema_field_rejects_bad_definitions() -> None:
    with pytest.raises(ValueError):
        SchemaField("list")
    with pytest.raises(ValueError):
        SchemaField("enum")


# --- policy linting --------------------------------------------------------


def test_clean_config_has_no_findings() -> None:
    schema = {"db.host": SchemaField("str", required=True)}
    assert lint_config(_layers(), "production-eu", schema) == []


def test_secret_like_key_with_plaintext_value() -> None:
    layers = [
        Layer("base", {"db": {"password": "hunter2", "api_token": "${API_TOKEN}", "user": "app"}}),
        Layer("staging", {"vault": {"api_key": "vault:kv/app#key"}}, extends="base"),
    ]
    findings = lint_config(layers, "staging", {"vault.api_key": SchemaField("str")})
    assert findings == [
        LintFinding("db.password", "secret-plaintext", "error", "base", "secret-like value stored in plaintext")
    ]


def test_credential_shaped_value_under_innocent_key() -> None:
    access = "AKIA" + "ABCD" * 4
    layers = [Layer("base", {"aws": {"id": access}})]
    findings = lint_config(layers, "base")
    assert [(f.path, f.rule, f.layer) for f in findings] == [("aws.id", "secret-plaintext", "base")]


def test_production_debug_flag() -> None:
    layers = _layers()
    layers["production-eu"] = Layer("production-eu", {"app": {"debug": True}}, extends="production")
    findings = lint_config(layers, "production-eu")
    assert [(f.path, f.rule, f.severity, f.layer) for f in findings] == [
        ("app.debug", "production-debug", "error", "production-eu")
    ]


def test_debug_flag_allowed_outside_production() -> None:
    layers = [Layer("base", {"debug": "true"}), Layer("dev", {"debug": "true"}, extends="base")]
    assert lint_config(layers, "dev") == []


def test_missing_required_key_has_no_layer() -> None:
    schema = {"db.user": SchemaField("str", required=True), "db.host": SchemaField("str", required=True)}
    findings = lint_config(_layers(), "production", schema)
    assert findings == [LintFinding("db.user", "missing-required", "error", None, "required key is missing")]


def test_schema_invalid_reports_provenance() -> None:
    schema = {"db.port": SchemaField("int", maximum=6000)}
    findings = lint_config(_layers(), "production-eu", schema)
    assert [(f.path, f.rule, f.layer) for f in findings] == [("db.port", "schema-invalid", "production-eu")]


def test_unused_override_key() -> None:
    layers = _layers()
    layers["production-eu"] = Layer(
        "production-eu", {"db": {"prot": 6432}, "region": "eu", "feature": {"x": 1}}, extends="production"
    )
    findings = lint_config(layers, "production-eu", {"feature.x": SchemaField("int")})
    assert [(f.path, f.rule, f.severity, f.layer) for f in findings] == [
        ("db.prot", "unused-override", "warning", "production-eu"),
        ("region", "unused-override", "warning", "production-eu"),
    ]


def test_findings_sorted_deterministically() -> None:
    layers = [
        Layer("base", {"debug": False, "token": "plain"}),
        Layer("prod", {"debug": True, "zeta": 1, "alpha": 2}, extends="base"),
    ]
    schema = {"must": SchemaField("int", required=True)}
    first = lint_config(layers, "prod", schema)
    assert first == lint_config(list(reversed(layers)), "prod", schema)
    assert [(f.severity, f.path, f.rule) for f in first] == [
        ("error", "debug", "production-debug"),
        ("error", "must", "missing-required"),
        ("error", "token", "secret-plaintext"),
        ("warning", "alpha", "unused-override"),
        ("warning", "zeta", "unused-override"),
    ]


def test_lint_propagates_cycle_errors() -> None:
    with pytest.raises(InheritanceCycleError):
        lint_config([Layer("a", {}, extends="b"), Layer("b", {}, extends="a")], "a")
