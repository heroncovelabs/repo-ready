import json

import pytest

from repo_ready.lockfile_reconciler_l23_b01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    DriftEntry,
    DriftReport,
    Pin,
    parse_pins,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    ResolutionError,
    parse_constraint,
    parse_specifier,
    parse_version,
    resolve,
    satisfies,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


def ok(version: str, spec: str) -> bool:
    return all(satisfies(parse_version(version), clause) for clause in parse_constraint(spec))


# ---- versions and ordering ----


def test_trailing_zeros_are_insignificant():
    assert parse_version("1.0") == parse_version("1.0.0")
    assert not parse_version("1.0") < parse_version("1.0.0")


def test_pep440_pre_release_ordering():
    ordered = ["1.0.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0.post1", "1.1"]
    versions = [parse_version(t) for t in ordered]
    assert versions == sorted(versions)
    assert versions[0] < versions[-1]


def test_epoch_dominates_release():
    assert parse_version("1!0.1") > parse_version("9.9")


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..2", "1.0+", None, 3])
def test_malformed_version_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


# ---- specifiers ----


@pytest.mark.parametrize(
    "version, spec, expected",
    [
        ("1.4.5", "~=1.4.2", True),
        ("1.4.2", "~=1.4.2", True),
        ("1.5.0", "~=1.4.2", False),
        ("1.4.1", "~=1.4.2", False),
        ("2.0", "~=1.4.2", False),
        ("1.9", "~=1.4", True),
        ("2.0", "~=1.4", False),
        ("1.0", "==1.0.0", True),
        ("4.1", "==4.*", True),
        ("5.0", "==4.*", False),
        ("1.0", "!=1.0", False),
        ("1.1", "!=1.0", True),
        ("1.0.1", ">1.0", True),
        ("1.0", ">1.0", False),
        ("1.0", ">=1.0", True),
        ("0.9", ">=1.0", False),
        ("1.0", "<=1.0", True),
        ("1.0", "<1.0", False),
        ("1.2", ">=1.0,<2.0", True),
        ("2.0", ">=1.0,<2.0", False),
    ],
)
def test_constraint_evaluation(version, spec, expected):
    assert ok(version, spec) is expected


def test_empty_constraint_accepts_everything():
    assert parse_constraint("") == ()
    assert parse_constraint("   ") == ()


@pytest.mark.parametrize("bad", ["", "~1.0", "~=1", "==", "<>1.0", "*=1.0", "4.*"])
def test_malformed_specifier_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_specifier(bad)


def test_wildcard_only_allowed_with_equality():
    with pytest.raises(ValueError):
        parse_specifier(">=4.*")


# ---- resolution ----


def test_resolve_picks_highest_compatible():
    index = {"app": {"1.0": {}, "2.0": {}, "3.0": {}}}
    assert resolve({"app": ">=1.0,<3.0"}, index) == {"app": "2.0"}


def test_resolve_follows_transitive_dependencies_sorted_by_name():
    index = {
        "web": {"1.0": {"util": ">=1.0"}},
        "util": {"1.0": {"core": "==2.0"}, "2.0": {"core": "==3.0"}},
        "core": {"2.0": {}, "3.0": {}},
    }
    assert resolve({"web": ""}, index) == {"core": "3.0", "util": "2.0", "web": "1.0"}


def test_diamond_conflict_backtracks_to_compatible_versions():
    index = {
        "a": {"2.0": {"c": ">=2"}, "1.0": {"c": ">=1"}},
        "b": {"1.0": {"c": "<2"}},
        "c": {"1.0": {}, "2.0": {}},
    }
    assert resolve({"a": "", "b": ""}, index) == {"a": "1.0", "b": "1.0", "c": "1.0"}


def test_unsatisfiable_graph_explains_conflict():
    index = {"b": {"1.0": {"c": ">=2"}}, "c": {"1.0": {}}}
    with pytest.raises(ResolutionError) as exc:
        resolve({"b": ""}, index)
    assert "c" in str(exc.value)
    assert "b==1.0" in str(exc.value)


def test_unknown_package_is_unsatisfiable():
    with pytest.raises(ResolutionError, match="unknown package ghost"):
        resolve({"ghost": ""}, {})


def test_resolve_rejects_duplicate_root_after_normalization():
    with pytest.raises(ValueError):
        resolve({"Foo_Bar": "", "foo-bar": ""}, {})


# ---- lockfile parsing ----


def test_parse_pins_normalizes_names_and_collects_hashes():
    text = (
        "# header\n"
        "--index-url https://example.invalid/simple\n"
        f"Foo_Bar==1.0 --hash={HASH_B} --hash={HASH_A}\n"
        f"pluggy==1.6.0 \\\n    --hash={HASH_A}\n"
    )
    pins = parse_pins(text)
    assert sorted(pins) == ["foo-bar", "pluggy"]
    assert pins["foo-bar"] == Pin("foo-bar", "1.0", tuple(sorted([HASH_A, HASH_B])))
    assert pins["pluggy"].hashes == (HASH_A,)


@pytest.mark.parametrize(
    "text",
    ["flask\n", "flask>=2.0\n", "flask==\n", "flask==1.0\nflask==1.0\n", "flask==1..0\n"],
)
def test_parse_pins_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_pins(text)


def test_parse_pins_empty_text_is_empty():
    assert parse_pins("") == {}
    assert parse_pins("# only comments\n") == {}


# ---- drift classification ----


def pins(**versions):
    return {name.replace("_", "-"): Pin(name.replace("_", "-"), v, ()) for name, v in versions.items()}


def test_reconcile_classifies_every_kind():
    old = {
        "alpha": Pin("alpha", "1.0", (HASH_A,)),
        "beta": Pin("beta", "2.0", ()),
        "gamma": Pin("gamma", "3.0", ()),
        "delta": Pin("delta", "4.0", (HASH_A,)),
        "same": Pin("same", "1.0", ()),
    }
    new = {
        "alpha": Pin("alpha", "1.1", (HASH_A,)),
        "beta": Pin("beta", "1.9", ()),
        "delta": Pin("delta", "4.0", (HASH_B,)),
        "epsilon": Pin("epsilon", "0.1", (HASH_A,)),
        "same": Pin("same", "1.0", ()),
    }
    report = reconcile(old, new)
    assert [(e.name, e.kind) for e in report.entries] == [
        ("alpha", UPGRADED),
        ("beta", DOWNGRADED),
        ("delta", HASH_MISMATCH),
        ("epsilon", ADDED),
        ("gamma", REMOVED),
    ]
    assert report.counts == {ADDED: 1, REMOVED: 1, UPGRADED: 1, DOWNGRADED: 1, HASH_MISMATCH: 1}
    assert not report.clean


def test_hash_mismatch_detected_for_same_version():
    old = {"req": Pin("req", "1.0", (HASH_A,))}
    new = {"req": Pin("req", "1.0", (HASH_B,))}
    (entry,) = reconcile(old, new).entries
    assert entry == DriftEntry("req", HASH_MISMATCH, "1.0", "1.0", (HASH_A,), (HASH_B,))


def test_identical_snapshots_are_clean():
    snapshot = {"x": Pin("x", "1.0", (HASH_A,))}
    report = reconcile(snapshot, dict(snapshot))
    assert report.clean
    assert report.entries == ()


def test_upgrade_uses_version_ordering_not_text():
    report = reconcile({"p": Pin("p", "1.9", ())}, {"p": Pin("p", "1.10", ())})
    assert report.entries[0].kind == UPGRADED


# ---- report rendering ----


def test_render_json_is_sorted_and_exact():
    report = reconcile({"zeta": Pin("zeta", "1.0", ())}, {"alpha": Pin("alpha", "2.0", ())})
    data = json.loads(render_json(report))
    assert data["clean"] is False
    assert data["counts"][ADDED] == 1
    assert data["counts"][REMOVED] == 1
    assert [e["name"] for e in data["entries"]] == ["alpha", "zeta"]
    assert data["entries"][0] == {
        "name": "alpha",
        "kind": "added",
        "old": None,
        "new": "2.0",
        "old_hashes": [],
        "new_hashes": [],
    }
    assert render_json(report) == render_json(report)


def test_render_markdown_table_sorted_by_name():
    report = reconcile(
        {"zeta": Pin("zeta", "1.0", ())},
        {"alpha": Pin("alpha", "2.0", ()), "zeta": Pin("zeta", "0.5", ())},
    )
    text = render_markdown(report)
    assert "| alpha | added | - | 2.0 |" in text
    assert "| zeta | downgraded | 1.0 | 0.5 |" in text
    assert text.index("| alpha |") < text.index("| zeta |")


def test_render_markdown_clean_report():
    assert "No drift detected." in render_markdown(DriftReport())


def test_render_markdown_shows_hash_digests_on_mismatch():
    report = reconcile({"req": Pin("req", "1.0", (HASH_A,))}, {"req": Pin("req", "1.0", (HASH_B,))})
    text = render_markdown(report)
    assert f"| req | hash_mismatch | 1.0 ({HASH_A}) | 1.0 ({HASH_B}) |" in text
