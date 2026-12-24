import json

import pytest

from repo_ready.lockfile_reconciler_l23_b01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    LockParseError,
    LockPin,
    parse_lock,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidConstraintError,
    InvalidVersionError,
    ResolutionError,
    parse_constraint,
    parse_version,
    resolve,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


# --- version parsing and ordering ---------------------------------------


def test_release_ordering_and_zero_padding():
    assert parse_version("1.0") == parse_version("1")
    assert parse_version("1.0.0") == parse_version("1")
    assert parse_version("1.10") > parse_version("1.9")
    assert parse_version("2.0.0") > parse_version("1.99.99")


def test_pre_post_dev_ordering():
    ordered = ["1.0.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0.post1", "1.1.dev1"]
    versions = [parse_version(t) for t in ordered]
    assert versions == sorted(versions)
    assert parse_version("1.0rc2") < parse_version("1.0")


def test_epoch_dominates():
    assert parse_version("1!0.1") > parse_version("99.0")


def test_local_label_sorts_after_public():
    assert parse_version("1.0+abc") > parse_version("1.0")
    assert parse_version("1.0+abc.1") > parse_version("1.0+abc")


def test_alternate_spellings_normalize():
    assert parse_version("1.0-alpha1") == parse_version("1.0a1")
    assert parse_version("1.0c1") == parse_version("1.0rc1")
    assert parse_version("1.0-1") == parse_version("1.0.post1")


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..0", "1.0.x", "v1.0", None, 1])
def test_invalid_version_raises(bad):
    with pytest.raises(InvalidVersionError):
        parse_version(bad)


# --- constraints ----------------------------------------------------------


def test_compatible_release_two_components():
    c = parse_constraint("~=2.2")
    assert c.allows("2.2") is True
    assert c.allows("2.9") is True
    assert c.allows("3.0") is False
    assert c.allows("2.1") is False


def test_compatible_release_three_components():
    c = parse_constraint("~=1.4.2")
    assert c.allows("1.4.2") is True
    assert c.allows("1.4.9") is True
    assert c.allows("1.5.0") is False
    assert c.allows("1.4.1") is False


def test_compatible_release_needs_two_components():
    with pytest.raises(InvalidConstraintError):
        parse_constraint("~=1")


def test_comparison_operators():
    assert parse_constraint(">=1.0,<2.0").allows("1.5") is True
    assert parse_constraint(">=1.0,<2.0").allows("2.0") is False
    assert parse_constraint(">1.0").allows("1.0") is False
    assert parse_constraint("<=1.0").allows("1.0") is True
    assert parse_constraint("<1.0").allows("1.0") is False
    assert parse_constraint("!=1.5").allows("1.5") is False
    assert parse_constraint("==1.5").allows("1.5.0") is True


def test_wildcard_equality():
    assert parse_constraint("==1.4.*").allows("1.4.7") is True
    assert parse_constraint("==1.4.*").allows("1.5") is False
    assert parse_constraint("!=1.4.*").allows("1.4.0") is False


def test_empty_constraint_allows_everything():
    assert parse_constraint("").allows("0.0.1") is True
    assert parse_constraint("   ").allows("99.0") is True


@pytest.mark.parametrize("bad", [">=", "=1.0", "~=1.0.*", "<=1.*", ">=1.0,,<2", "foo>1", "~= "])
def test_invalid_constraint_raises(bad):
    with pytest.raises(InvalidConstraintError):
        parse_constraint(bad)


def test_non_string_constraint_raises():
    with pytest.raises(InvalidConstraintError):
        parse_constraint(None)


# --- resolution -----------------------------------------------------------


def test_resolve_picks_highest_compatible():
    index = {
        "app": {"1.0": {}},
    }
    assert resolve({"app": ">=1.0"}, index) == {"app": "1.0"}


def test_resolve_highest_with_upper_bound():
    index = {"lib": {"1.0": {}, "1.5": {}, "2.0": {}}}
    assert resolve({"lib": "<2"}, index) == {"lib": "1.5"}


def test_resolve_transitive_dependency():
    index = {
        "web": {"2.0": {"util": ">=1.0"}},
        "util": {"1.0": {}, "1.2": {}},
    }
    assert resolve({"web": ""}, index) == {"util": "1.2", "web": "2.0"}


def test_diamond_conflict_backtracks_to_lower_shared_version():
    index = {
        "left": {"2.0": {"base": ">=2.0"}, "1.0": {"base": ">=1.0,<2.0"}},
        "right": {"1.0": {"base": "<2.0"}},
        "base": {"1.0": {}, "2.0": {}},
    }
    result = resolve({"left": "", "right": ""}, index)
    assert result == {"base": "1.0", "left": "1.0", "right": "1.0"}


def test_unsatisfiable_diamond_explains_conflict():
    index = {
        "a": {"1.0": {"shared": "==1.0"}},
        "b": {"1.0": {"shared": "==2.0"}},
        "shared": {"1.0": {}, "2.0": {}},
    }
    with pytest.raises(ResolutionError) as excinfo:
        resolve({"a": "", "b": ""}, index)
    assert "unsatisfiable" in excinfo.value.explanation
    assert "shared" in excinfo.value.explanation


def test_missing_package_is_unsatisfiable():
    with pytest.raises(ResolutionError):
        resolve({"ghost": ""}, {})


def test_resolve_is_deterministic():
    index = {"x": {"1.0": {}, "2.0": {}}}
    assert resolve({"x": ""}, index) == resolve({"x": ""}, index) == {"x": "2.0"}


def test_resolve_rejects_bad_package_name():
    with pytest.raises(ValueError):
        resolve({"bad name!": ""}, {})


# --- lockfile parsing -----------------------------------------------------


def test_parse_lock_basic_and_normalized_names():
    text = (
        "# header\n"
        "--index-url https://example.invalid/simple\n"
        f"Flask_Api==2.0.1 --hash={H1}\n"
        "pluggy===1.6.0\n"
    )
    pins = parse_lock(text)
    assert sorted(pins) == ["flask-api", "pluggy"]
    assert pins["flask-api"] == LockPin("flask-api", "2.0.1", (H1,))
    assert pins["pluggy"].hashes == ()


def test_parse_lock_continuation_and_multiple_hashes():
    text = f"pkg==1.0 \\\n    --hash={H1} \\\n    --hash={H2}\n"
    pins = parse_lock(text)
    assert pins["pkg"].hashes == tuple(sorted((H1, H2)))


@pytest.mark.parametrize(
    "text",
    ["flask>=2.0\n", "flask\n", "pkg==1.0.x\n", "pkg==1.0\npkg==2.0\n", 42],
)
def test_parse_lock_rejects_malformed(text):
    with pytest.raises(LockParseError):
        parse_lock(text)


def test_parse_lock_empty_text():
    assert parse_lock("") == {}
    assert parse_lock("# only a comment\n\n") == {}


# --- drift reconciliation -------------------------------------------------


def pins(**versions):
    return {name: LockPin(name, v, (H1,)) for name, v in versions.items()}


def test_reconcile_classifies_every_kind_sorted_by_name():
    old = {
        "zeta": LockPin("zeta", "1.0", (H1,)),
        "alpha": LockPin("alpha", "1.0", (H1,)),
        "beta": LockPin("beta", "2.0", (H1,)),
        "gamma": LockPin("gamma", "1.0", (H1,)),
        "delta": LockPin("delta", "1.0", (H1,)),
    }
    new = {
        "zeta": LockPin("zeta", "1.0", (H2,)),
        "alpha": LockPin("alpha", "1.1", (H1,)),
        "beta": LockPin("beta", "1.9", (H1,)),
        "gamma": LockPin("gamma", "1.0", (H1,)),
        "eps": LockPin("eps", "0.1", (H1,)),
    }
    report = reconcile(old, new)
    assert [(e.name, e.kind) for e in report.entries] == [
        ("alpha", UPGRADED),
        ("beta", DOWNGRADED),
        ("delta", REMOVED),
        ("eps", ADDED),
        ("zeta", HASH_MISMATCH),
    ]
    alpha = report.entries[0]
    assert (alpha.old, alpha.new) == ("1.0", "1.1")
    delta = report.entries[2]
    assert (delta.old, delta.new) == ("1.0", None)
    eps = report.entries[3]
    assert (eps.old, eps.new) == (None, "0.1")


def test_hash_mismatch_detected_on_same_version():
    old = {"pkg": LockPin("pkg", "1.0", (H1,))}
    new = {"pkg": LockPin("pkg", "1.0", (H2,))}
    report = reconcile(old, new)
    (entry,) = report.entries
    assert entry.kind == HASH_MISMATCH
    assert entry.old_hashes == (H1,)
    assert entry.new_hashes == (H2,)


def test_identical_locks_are_clean():
    old = {"pkg": LockPin("pkg", "1.0", (H1,))}
    report = reconcile(old, dict(old))
    assert report.clean is True
    assert report.entries == ()


def test_upgrade_compares_versions_not_text():
    old = {"pkg": LockPin("pkg", "1.9", ())}
    new = {"pkg": LockPin("pkg", "1.10", ())}
    assert reconcile(old, new).entries[0].kind == UPGRADED


def test_by_kind_filters():
    report = reconcile(pins(a="1.0"), pins(a="0.9", b="1.0"))
    assert [e.name for e in report.by_kind(DOWNGRADED)] == ["a"]
    assert [e.name for e in report.by_kind(ADDED)] == ["b"]
    assert report.by_kind(REMOVED) == ()


# --- report rendering -----------------------------------------------------


def test_render_json_is_sorted_and_counted():
    report = reconcile(pins(b="1.0", a="1.0"), pins(b="2.0", a="1.0", c="3.0"))
    data = json.loads(render_json(report))
    assert data["clean"] is False
    assert data["counts"]["upgraded"] == 1
    assert data["counts"]["added"] == 1
    assert data["counts"]["hash_mismatch"] == 0
    assert [e["name"] for e in data["entries"]] == ["b", "c"]
    assert data["entries"][0] == {
        "name": "b",
        "kind": "upgraded",
        "old": "1.0",
        "new": "2.0",
        "old_hashes": [H1],
        "new_hashes": [H1],
    }
    assert render_json(report) == render_json(report)


def test_render_markdown_table_and_summary():
    report = reconcile(pins(b="1.0", a="1.0"), pins(b="2.0"))
    text = render_markdown(report)
    assert text.startswith("# Lockfile drift report\n")
    assert "Summary: added: 0, removed: 1, upgraded: 1, downgraded: 0, hash_mismatch: 0" in text
    assert "## Upgraded\n\n| Package | Old | New |\n| --- | --- | --- |\n| b | 1.0 | 2.0 |" in text
    assert "| a | 1.0 | - |" in text
    assert text.index("| a |") < text.index("## Upgraded")


def test_render_markdown_clean_report():
    report = reconcile(pins(a="1.0"), pins(a="1.0"))
    assert render_markdown(report) == "# Lockfile drift report\n\nNo drift detected.\n"


def test_round_trip_parse_then_reconcile():
    old = parse_lock(f"flask==2.0 --hash={H1}\nrequests==2.0 --hash={H1}\n")
    new = parse_lock(f"flask==2.1 --hash={H1}\nrequests==2.0 --hash={H2}\n")
    report = reconcile(old, new)
    assert [(e.name, e.kind) for e in report.entries] == [
        ("flask", UPGRADED),
        ("requests", HASH_MISMATCH),
    ]
