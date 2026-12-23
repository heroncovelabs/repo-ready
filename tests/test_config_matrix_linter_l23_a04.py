import pytest

from repo_ready.config_linter_l23_a04 import LintFinding, is_placeholder, lint_config
from repo_ready.config_resolver_l23_a04 import (
    ConfigError,
    ConfigValidationError,
    CyclicInheritanceError,
    FieldSpec,
    Layer,
    ResolvedConfig,
    UnresolvedVariableError,
    flatten,
    inheritance_chain,
    resolve_config,
)


def chain_layers():
    return {
        "base": Layer("base", {"a": 1, "db": {"host": "h", "port": 5432}}),
        "staging": Layer("staging", {"db": {"host": "s"}}, extends="base"),
        "production": Layer("production", {"db": {"port": 6000}, "debug": False}, extends="staging"),
    }


def test_deep_merge_follows_inheritance_chain():
    result = resolve_config(chain_layers(), "production")
    assert result.values == {"a": 1, "db": {"host": "s", "port": 6000}, "debug": False}
    assert result.environment == "production"


def test_provenance_records_layer_per_leaf():
    result = resolve_config(chain_layers(), "production")
    assert result.provenance == {
        "a": "base",
        "db.host": "staging",
        "db.port": "production",
        "debug": "production",
    }
    assert list(result.provenance) == sorted(result.provenance)


def test_base_environment_only_uses_base():
    result = resolve_config(chain_layers(), "base")
    assert result.values == {"a": 1, "db": {"host": "h", "port": 5432}}
    assert set(result.provenance.values()) == {"base"}


def test_lists_are_replaced_not_merged():
    layers = {
        "base": Layer("base", {"hosts": ["a", "b"]}),
        "prod": Layer("prod", {"hosts": ["c"]}, extends="base"),
    }
    assert resolve_config(layers, "prod").values == {"hosts": ["c"]}


def test_leaf_replacing_mapping_drops_nested_provenance():
    layers = {
        "base": Layer("base", {"cache": {"ttl": 5}}),
        "prod": Layer("prod", {"cache": 0}, extends="base"),
    }
    result = resolve_config(layers, "prod")
    assert result.values == {"cache": 0}
    assert result.provenance == {"cache": "prod"}


def test_overrides_apply_last_and_report_unmatched_paths():
    result = resolve_config(
        chain_layers(),
        "production",
        overrides={"db": {"host": "o"}, "new": {"k": 1}},
    )
    assert result.values["db"]["host"] == "o"
    assert result.provenance["db.host"] == "override"
    assert result.provenance["new.k"] == "override"
    assert result.unmatched_overrides == ("new.k",)


def test_inheritance_chain_orders_root_first():
    assert inheritance_chain(chain_layers(), "production") == ("base", "staging", "production")
    assert inheritance_chain(chain_layers(), "base") == ("base",)


def test_two_layer_cycle_is_detected():
    layers = {
        "a": Layer("a", {}, extends="b"),
        "b": Layer("b", {}, extends="a"),
    }
    with pytest.raises(CyclicInheritanceError) as info:
        resolve_config(layers, "a")
    assert info.value.cycle == ("a", "b", "a")
    assert "a -> b -> a" in str(info.value)


def test_self_extension_is_a_cycle():
    layers = {"a": Layer("a", {}, extends="a")}
    with pytest.raises(CyclicInheritanceError) as info:
        resolve_config(layers, "a")
    assert info.value.cycle == ("a", "a")


def test_cycle_below_root_reports_only_the_loop():
    layers = {
        "base": Layer("base", {}),
        "x": Layer("x", {}, extends="y"),
        "y": Layer("y", {}, extends="x"),
    }
    with pytest.raises(CyclicInheritanceError) as info:
        inheritance_chain(layers, "x")
    assert info.value.cycle == ("x", "y", "x")


def test_unknown_layer_and_parent_are_rejected():
    with pytest.raises(ConfigError, match="unknown layer 'ghost'"):
        resolve_config({"base": Layer("base", {})}, "ghost")
    layers = {"prod": Layer("prod", {}, extends="missing")}
    with pytest.raises(ConfigError, match="unknown layer 'missing'"):
        resolve_config(layers, "prod")


@pytest.mark.parametrize("env", ["", None, 3])
def test_invalid_environment_rejected(env):
    with pytest.raises(ConfigError):
        resolve_config({"base": Layer("base", {})}, env)


def test_reserved_override_layer_name_rejected():
    with pytest.raises(ConfigError, match="reserved"):
        resolve_config({"override": Layer("override", {})}, "override")


@pytest.mark.parametrize("bad_key", ["", "a.b", 7])
def test_invalid_keys_rejected(bad_key):
    layers = {"base": Layer("base", {bad_key: 1})}
    with pytest.raises(ConfigError, match="invalid key"):
        resolve_config(layers, "base")


def test_interpolation_substitutes_and_keeps_typed_values():
    layers = {
        "base": Layer(
            "base",
            {"url": "https://${HOST}:${PORT}", "port": "${PORT}", "tags": ["${HOST}"]},
        )
    }
    result = resolve_config(layers, "base", variables={"HOST": "example.com", "PORT": 8080})
    assert result.values == {"url": "https://example.com:8080", "port": 8080, "tags": ["example.com"]}


def test_unresolved_variables_fail_closed_with_sorted_names():
    layers = {"base": Layer("base", {"svc": {"url": "${HOST}/${ZETA}/${ALPHA}"}})}
    with pytest.raises(UnresolvedVariableError) as info:
        resolve_config(layers, "base", variables={"HOST": "h"})
    assert info.value.path == "svc.url"
    assert info.value.names == ("ALPHA", "ZETA")
    assert isinstance(info.value, ConfigError)


def test_plain_dollar_without_braces_is_not_a_reference():
    layers = {"base": Layer("base", {"price": "$5 and $HOME"})}
    assert resolve_config(layers, "base").values == {"price": "$5 and $HOME"}


SCHEMA = {
    "name": FieldSpec("str", required=True),
    "db.port": FieldSpec("int", minimum=1, maximum=65535),
    "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
    "debug": FieldSpec("bool"),
    "level": FieldSpec("enum", choices=("info", "warn")),
}


def test_schema_accepts_valid_values():
    layers = {
        "base": Layer(
            "base",
            {"name": "svc", "db": {"port": 5432}, "ratio": 1, "debug": False, "level": "info"},
        )
    }
    assert resolve_config(layers, "base", schema=SCHEMA).values["ratio"] == 1


def test_schema_reports_all_issues_sorted_by_path():
    layers = {
        "base": Layer(
            "base",
            {"db": {"port": 0}, "ratio": 1.5, "debug": "yes", "level": "debug"},
        )
    }
    with pytest.raises(ConfigValidationError) as info:
        resolve_config(layers, "base", schema=SCHEMA)
    paths = [issue.path for issue in info.value.issues]
    assert paths == ["db.port", "debug", "level", "name", "ratio"]
    messages = {issue.path: issue.message for issue in info.value.issues}
    assert messages["name"] == "required key is missing"
    assert messages["debug"] == "expected bool, got str"
    assert messages["ratio"] == "must be <= 1.0, got 1.5"
    assert messages["db.port"] == "must be >= 1, got 0"


def test_schema_rejects_bool_as_int_and_string_as_number():
    layers = {"base": Layer("base", {"name": "x", "db": {"port": True}})}
    with pytest.raises(ConfigValidationError) as info:
        resolve_config(layers, "base", schema={"db.port": FieldSpec("int")})
    assert info.value.issues[0].message == "expected int, got bool"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "decimal"},
        {"type": "enum"},
        {"type": "str", "choices": ("a",)},
        {"type": "str", "minimum": 1},
        {"type": "int", "minimum": 5, "maximum": 1},
    ],
)
def test_invalid_field_specs_rejected(kwargs):
    with pytest.raises(ConfigError):
        FieldSpec(**kwargs)


def test_flatten_yields_dotted_leaves():
    assert flatten({"a": {"b": {"c": 1}}, "d": 2}) == {"a.b.c": 1, "d": 2}
    assert flatten({}) == {}


def test_malformed_layers_rejected():
    with pytest.raises(ConfigError):
        resolve_config({"base": {"values": {}}}, "base")
    with pytest.raises(ConfigError):
        resolve_config(["base"], "base")
    with pytest.raises(ConfigError):
        resolve_config({"base": Layer("base", {}, extends="")}, "base")


def test_empty_environment_set_resolves_to_empty_config():
    result = resolve_config({"base": Layer("base", {})}, "base")
    assert result == ResolvedConfig("base", {}, {}, ())


# ---- linter -------------------------------------------------------------


def make_resolved(environment, values, provenance, unmatched=()):
    return ResolvedConfig(environment, values, provenance, tuple(unmatched))


def test_secret_plaintext_is_flagged_with_path_and_layer():
    result = resolve_config(
        {
            "base": Layer("base", {"db": {"password": "hunter2"}}),
        },
        "base",
    )
    findings = lint_config(result)
    assert findings == [
        LintFinding(
            "db.password",
            "secret-plaintext",
            "high",
            "secret-named key 'db.password' holds a plaintext value",
            "base",
            "base",
        )
    ]


def test_placeholders_and_non_strings_are_not_secret_findings():
    result = make_resolved(
        "dev",
        {"a_token": "${API_TOKEN}", "b_secret": "<changeme>", "c_key": "", "d_password": 12345},
        {"a_token": "base", "b_secret": "base", "c_key": "base", "d_password": "base"},
    )
    assert lint_config(result) == []


@pytest.mark.parametrize(
    "value,expected",
    [("", True), ("   ", True), ("changeme", True), ("xxxx", True), ("${X}", True), ("hunter2", False)],
)
def test_is_placeholder(value, expected):
    assert is_placeholder(value) is expected


def test_production_debug_flag_flagged_only_in_production():
    layers = {
        "base": Layer("base", {"app": {"debug": True}}),
        "staging": Layer("staging", {}, extends="base"),
        "production": Layer("production", {}, extends="base"),
    }
    prod = lint_config(resolve_config(layers, "production"))
    assert [(f.path, f.rule, f.severity, f.layer) for f in prod] == [
        ("app.debug", "production-debug", "high", "base")
    ]
    assert lint_config(resolve_config(layers, "staging")) == []


def test_debug_false_in_production_is_clean():
    layers = {
        "base": Layer("base", {"debug": False}),
        "production": Layer("production", {}, extends="base"),
    }
    assert lint_config(resolve_config(layers, "production")) == []


def test_missing_required_key_reported_with_no_layer():
    result = resolve_config({"base": Layer("base", {"name": "x"})}, "base")
    findings = lint_config(result, schema={"name": FieldSpec("str", required=True), "api.key": FieldSpec("str", required=True), "opt": FieldSpec("str")})
    assert findings == [
        LintFinding(
            "api.key",
            "missing-required",
            "high",
            "required key 'api.key' is missing",
            None,
            "base",
        )
    ]


def test_unused_override_reported_low_with_override_layer():
    result = resolve_config(
        {"base": Layer("base", {"a": 1})},
        "base",
        overrides={"a": 2, "extra": {"flag": True}},
    )
    findings = lint_config(result)
    assert [(f.path, f.rule, f.severity, f.layer) for f in findings] == [
        ("extra.flag", "unused-override", "low", "override")
    ]


def test_findings_are_sorted_deterministically():
    layers = {
        "base": Layer("base", {"zeta": {"token": "abc123xyz"}, "alpha": {"password": "pw"}, "debug": True}),
        "production": Layer("production", {}, extends="base"),
    }
    result = resolve_config(layers, "production", overrides={"omega": 1})
    findings = lint_config(result, schema={"needed": FieldSpec("int", required=True)})
    keys = [(f.path, f.rule, f.message) for f in findings]
    assert keys == sorted(keys)
    assert [f.path for f in findings] == ["alpha.password", "debug", "needed", "omega", "zeta.token"]
    assert lint_config(result, schema={"needed": FieldSpec("int", required=True)}) == findings


def test_lint_rejects_malformed_inputs():
    with pytest.raises(ConfigError):
        lint_config({"values": {}})
    result = make_resolved("base", {}, {})
    with pytest.raises(ConfigError):
        lint_config(result, schema=["name"])
    with pytest.raises(ConfigError):
        lint_config(result, schema={"x": "str"})


def test_empty_config_has_no_findings():
    assert lint_config(make_resolved("base", {}, {})) == []
