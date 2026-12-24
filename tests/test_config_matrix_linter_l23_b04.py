from __future__ import annotations

import pytest

from repo_ready.config_linter_l23_b04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    ConfigValidationError,
    CyclicInheritanceError,
    FieldSpec,
    UnresolvedVariableError,
    resolve_config,
)


def _docs() -> dict[str, dict]:
    return {
        "base": {"db": {"host": "localhost", "port": 5432}, "debug": False, "name": "app"},
        "production": {"extends": "base", "db": {"host": "db.prod"}},
    }


# ---------------------------------------------------------------- inheritance


def test_deep_merge_applies_layers_in_order() -> None:
    cfg = resolve_config(_docs(), "production")
    assert cfg.values == {"db": {"host": "db.prod", "port": 5432}, "debug": False, "name": "app"}
    assert cfg.layers == ("base", "production")
    assert cfg.environment == "production"


def test_provenance_records_layer_of_each_leaf() -> None:
    cfg = resolve_config(_docs(), "production")
    assert cfg.provenance == {"db.host": "production", "db.port": "base", "debug": "base", "name": "base"}
    assert cfg.layer_of("db.host") == "production"
    assert cfg.get("db.port") == 5432


def test_get_and_layer_of_raise_for_missing_paths() -> None:
    cfg = resolve_config(_docs(), "production")
    with pytest.raises(KeyError):
        cfg.get("db.user")
    with pytest.raises(KeyError):
        cfg.layer_of("db")


def test_lists_are_replaced_not_merged() -> None:
    docs = {"base": {"hosts": ["a", "b"]}, "dev": {"extends": "base", "hosts": ["c"]}}
    cfg = resolve_config(docs, "dev")
    assert cfg.values["hosts"] == ["c"]
    assert cfg.provenance == {"hosts": "dev"}


def test_multiple_parents_merge_in_listed_order() -> None:
    docs = {
        "a": {"x": 1, "y": 1},
        "b": {"y": 2, "z": 2},
        "env": {"extends": ["a", "b"]},
    }
    cfg = resolve_config(docs, "env")
    assert cfg.values == {"x": 1, "y": 2, "z": 2}
    assert cfg.provenance == {"x": "a", "y": "b", "z": "b"}
    assert cfg.layers == ("a", "b", "env")


def test_shared_ancestor_is_merged_once() -> None:
    docs = {
        "base": {"x": 1},
        "left": {"extends": "base", "l": 1},
        "right": {"extends": "base", "r": 1},
        "env": {"extends": ["left", "right"]},
    }
    cfg = resolve_config(docs, "env")
    assert cfg.layers == ("base", "left", "right", "env")
    assert cfg.provenance == {"x": "base", "l": "left", "r": "right"}


def test_overrides_win_and_are_tagged_override() -> None:
    cfg = resolve_config(_docs(), "production", {"debug": True, "db": {"port": 6000}})
    assert cfg.get("debug") is True
    assert cfg.get("db.port") == 6000
    assert cfg.provenance["debug"] == "override"
    assert cfg.provenance["db.port"] == "override"
    assert cfg.layers == ("base", "production", "override")
    assert cfg.unmatched_override_keys == ()


def test_override_key_no_layer_sets_is_reported_unmatched() -> None:
    cfg = resolve_config(_docs(), "production", {"new": {"x": 1}, "name": "other"})
    assert cfg.unmatched_override_keys == ("new.x",)
    assert cfg.get("name") == "other"


def test_document_without_extends_is_standalone() -> None:
    cfg = resolve_config({"solo": {"a": 1}}, "solo")
    assert cfg.values == {"a": 1}
    assert cfg.layers == ("solo",)


def test_input_documents_are_not_mutated() -> None:
    docs = _docs()
    resolve_config(docs, "production", {"db": {"port": 1}})
    assert docs["base"]["db"] == {"host": "localhost", "port": 5432}


# ------------------------------------------------------------------- cycles


def test_two_layer_cycle_is_detected() -> None:
    docs = {"a": {"extends": "b"}, "b": {"extends": "a"}}
    with pytest.raises(CyclicInheritanceError) as info:
        resolve_config(docs, "a")
    assert info.value.cycle == ("a", "b", "a")
    assert "a -> b -> a" in str(info.value)


def test_self_extension_is_a_cycle() -> None:
    with pytest.raises(CyclicInheritanceError) as info:
        resolve_config({"a": {"extends": "a"}}, "a")
    assert info.value.cycle == ("a", "a")


def test_cycle_below_the_environment_is_reported_from_its_start() -> None:
    docs = {"env": {"extends": "b"}, "b": {"extends": "c"}, "c": {"extends": "b"}}
    with pytest.raises(CyclicInheritanceError) as info:
        resolve_config(docs, "env")
    assert info.value.cycle == ("b", "c", "b")


def test_unknown_parent_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown layer 'missing'"):
        resolve_config({"env": {"extends": "missing"}}, "env")


def test_unknown_environment_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown layer 'nope'"):
        resolve_config(_docs(), "nope")


# ------------------------------------------------------------ malformed input


@pytest.mark.parametrize(
    "docs, env, message",
    [
        ({"base": {}}, "", "environment must be a non-empty string"),
        ({"base": {"a.b": 1}}, "base", "invalid key 'a.b'"),
        ({"base": {"": 1}}, "base", "invalid key ''"),
        ({"base": []}, "base", "must be a mapping"),
        ({"override": {}}, "override", "reserved for overrides"),
        ({"env": {"extends": 3}}, "env", "must be a string or a list"),
        ({"env": {"extends": [""]}}, "env", "non-empty string"),
    ],
)
def test_malformed_documents_raise_config_error(docs, env, message) -> None:
    with pytest.raises(ConfigError, match=message):
        resolve_config(docs, env)


def test_overrides_cannot_extend_and_must_be_mapping() -> None:
    with pytest.raises(ConfigError, match="cannot use 'extends'"):
        resolve_config(_docs(), "base", {"extends": "base"})
    with pytest.raises(ConfigError, match="overrides must be a mapping"):
        resolve_config(_docs(), "base", ["x"])  # type: ignore[arg-type]


def test_variables_must_have_string_values() -> None:
    with pytest.raises(ConfigError, match="must have a string value"):
        resolve_config({"base": {}}, "base", variables={"A": 1})  # type: ignore[dict-item]


# ------------------------------------------------------------- interpolation


def test_variables_are_interpolated_and_recorded() -> None:
    docs = {"base": {"url": "postgres://${DB_HOST}:5432/app", "plain": "x"}}
    cfg = resolve_config(docs, "base", variables={"DB_HOST": "db1"})
    assert cfg.get("url") == "postgres://db1:5432/app"
    assert cfg.get("plain") == "x"
    assert cfg.interpolated_keys == ("url",)


def test_unresolved_variable_fails_closed() -> None:
    docs = {"base": {"url": "postgres://${DB_HOST}/app"}}
    with pytest.raises(UnresolvedVariableError) as info:
        resolve_config(docs, "base", variables={})
    assert info.value.path == "url"
    assert info.value.variable == "DB_HOST"


def test_unresolved_variable_in_nested_key_reports_dotted_path() -> None:
    docs = {"base": {"db": {"dsn": "${MISSING}"}}}
    with pytest.raises(UnresolvedVariableError) as info:
        resolve_config(docs, "base")
    assert info.value.path == "db.dsn"


def test_variables_do_not_read_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_HOST_L23", "from-env")
    with pytest.raises(UnresolvedVariableError):
        resolve_config({"base": {"h": "${SOME_HOST_L23}"}}, "base")


def test_text_without_placeholder_is_not_interpolated() -> None:
    docs = {"base": {"price": "$5 and $HOME and {x}"}}
    cfg = resolve_config(docs, "base")
    assert cfg.get("price") == "$5 and $HOME and {x}"
    assert cfg.interpolated_keys == ()


# -------------------------------------------------------------------- schema


def test_schema_accepts_valid_values() -> None:
    schema = {
        "db.port": FieldSpec("int"),
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("low", "high")),
        "ratio": FieldSpec("range", minimum=0, maximum=1),
        "name": FieldSpec("str", required=True),
        "timeout": FieldSpec("float"),
    }
    docs = {"base": {"db": {"port": 1}, "debug": True, "level": "low", "ratio": 1, "name": "x", "timeout": 2}}
    cfg = resolve_config(docs, "base", schema=schema)
    assert cfg.get("ratio") == 1


def test_schema_reports_all_type_problems_sorted() -> None:
    schema = {
        "port": FieldSpec("int"),
        "level": FieldSpec("enum", choices=("low", "high")),
        "ratio": FieldSpec("range", minimum=0, maximum=1),
        "debug": FieldSpec("bool"),
    }
    docs = {"base": {"port": "80", "level": "medium", "ratio": 2, "debug": "yes"}}
    with pytest.raises(ConfigValidationError) as info:
        resolve_config(docs, "base", schema=schema)
    assert info.value.issues == (
        "debug: expected bool, got str",
        "level: value 'medium' is not one of ['low', 'high']",
        "port: expected int, got str",
        "ratio: 2 is outside 0..1",
    )


def test_bool_is_not_accepted_as_int_or_float() -> None:
    schema = {"n": FieldSpec("int"), "f": FieldSpec("float")}
    with pytest.raises(ConfigValidationError) as info:
        resolve_config({"base": {"n": True, "f": False}}, "base", schema=schema)
    assert info.value.issues == ("f: expected float, got bool", "n: expected int, got bool")


def test_int_is_accepted_for_float() -> None:
    cfg = resolve_config({"base": {"f": 3}}, "base", schema={"f": FieldSpec("float")})
    assert cfg.get("f") == 3


def test_absent_optional_schema_keys_are_not_validated() -> None:
    cfg = resolve_config({"base": {}}, "base", schema={"port": FieldSpec("int")})
    assert cfg.values == {}


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: FieldSpec("date"), "unknown field kind"),
        (lambda: FieldSpec("enum"), "at least one choice"),
        (lambda: FieldSpec("str", choices=("a",)), "only apply to enum"),
        (lambda: FieldSpec("range", minimum=0), "numeric minimum and maximum"),
        (lambda: FieldSpec("range", minimum=2, maximum=1), "greater than maximum"),
        (lambda: FieldSpec("int", minimum=0), "only apply to range"),
    ],
)
def test_invalid_field_specs_are_rejected(build, message) -> None:
    with pytest.raises(ValueError, match=message):
        build()


def test_invalid_schema_path_is_rejected() -> None:
    with pytest.raises(ConfigError, match="invalid schema path"):
        resolve_config({"base": {}}, "base", schema={"a..b": FieldSpec("int")})


# ------------------------------------------------------------------- linter


def _lint(docs, env, overrides=None, schema=None, variables=None) -> list[LintFinding]:
    if env not in docs:
        docs = {**docs, env: {"extends": "base"}}
    cfg = resolve_config(docs, env, overrides, variables=variables)
    return lint_config(cfg, schema)


def test_plaintext_secret_is_flagged_with_layer_and_path() -> None:
    docs = {"base": {"db": {"password": "hunter2"}}}
    findings = _lint(docs, "staging")
    assert findings == [
        LintFinding("secret-plaintext", "error", "db.password", "base", "secret 'db.password' is set to a plaintext value")
    ]


def test_injected_secret_is_not_flagged() -> None:
    docs = {"base": {"db": {"password": "${DB_PASSWORD}"}}}
    assert _lint(docs, "staging", variables={"DB_PASSWORD": "s3cret"}) == []


def test_empty_secret_is_not_flagged() -> None:
    assert _lint({"base": {"api_token": ""}}, "staging") == []


def test_secret_name_variants_are_detected() -> None:
    docs = {"base": {"API_KEY": "a", "clientSecret": "b", "access-token": "c", "name": "d"}}
    rules = [(f.path, f.rule) for f in _lint(docs, "dev")]
    assert rules == [("API_KEY", "secret-plaintext"), ("access-token", "secret-plaintext"), ("clientSecret", "secret-plaintext")]


def test_secret_override_is_attributed_to_override() -> None:
    findings = _lint({"base": {"token": "${T}"}}, "dev", overrides={"token": "literal"}, variables={"T": "x"})
    assert [(f.path, f.layer) for f in findings] == [("token", "override")]


def test_debug_enabled_in_production_is_an_error() -> None:
    docs = {"base": {"debug": True}, "production": {"extends": "base"}}
    findings = _lint(docs, "production")
    assert findings == [
        LintFinding("production-debug", "error", "debug", "base", "debug flag 'debug' is enabled in production")
    ]


def test_debug_names_are_matched_by_substring() -> None:
    docs = {"base": {"app": {"debug_mode": True}}}
    findings = _lint(docs, "prod")
    assert [(f.rule, f.path) for f in findings] == [("production-debug", "app.debug_mode")]


def test_debug_enabled_outside_production_is_allowed() -> None:
    docs = {"base": {"debug": True}}
    assert _lint(docs, "staging") == []


def test_debug_disabled_in_production_is_allowed() -> None:
    docs = {"base": {"debug": False}}
    assert _lint(docs, "production") == []


def test_missing_required_key_is_reported_with_empty_layer() -> None:
    schema = {"name": FieldSpec("str", required=True), "port": FieldSpec("int")}
    findings = _lint({"base": {"port": 1}}, "base", schema=schema)
    assert findings == [LintFinding("missing-required", "error", "name", "", "required key 'name' is missing")]


def test_present_required_key_is_not_reported() -> None:
    schema = {"name": FieldSpec("str", required=True)}
    assert _lint({"base": {"name": "x"}}, "base", schema=schema) == []


def test_missing_required_nested_key_uses_dotted_path() -> None:
    schema = {"db.host": FieldSpec("str", required=True)}
    findings = _lint({"base": {"db": {"port": 1}}}, "base", schema=schema)
    assert [(f.rule, f.path) for f in findings] == [("missing-required", "db.host")]


def test_missing_required_is_skipped_without_schema() -> None:
    assert _lint({"base": {}}, "base") == []


def test_unused_override_is_a_warning() -> None:
    findings = _lint({"base": {"port": 1}}, "base", overrides={"prot": 2})
    assert findings == [
        LintFinding("unused-override", "warning", "prot", "override", "override 'prot' matches no inherited key")
    ]


def test_used_override_is_not_reported() -> None:
    assert _lint({"base": {"port": 1}}, "base", overrides={"port": 2}) == []


def test_findings_are_sorted_by_path_then_rule() -> None:
    docs = {"base": {"zeta": {"password": "p"}, "alpha": {"debug": True}}}
    findings = _lint(docs, "prod", overrides={"omega": 1}, schema={"beta": FieldSpec("str", required=True)})
    assert [(f.path, f.rule) for f in findings] == [
        ("alpha.debug", "production-debug"),
        ("beta", "missing-required"),
        ("omega", "unused-override"),
        ("zeta.password", "secret-plaintext"),
    ]


def test_lint_rejects_wrong_input_types() -> None:
    with pytest.raises(TypeError):
        lint_config({"base": {}})  # type: ignore[arg-type]
    cfg = resolve_config({"base": {}}, "base")
    with pytest.raises(ValueError, match="must be a FieldSpec"):
        lint_config(cfg, {"x": "int"})  # type: ignore[dict-item]
