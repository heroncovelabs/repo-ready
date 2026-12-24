import json

import pytest

from repo_ready.lockfile_reconciler_l23_d01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    LockfileParseError,
    Pin,
    ReconciliationError,
    compute_drift,
    parse_lockfile,
    reconcile_lockfiles,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    Constraint,
    InvalidConstraintError,
    InvalidVersionError,
    PackageSpec,
    ResolutionError,
    Version,
    parse_constraint,
    solve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


# ---------------------------------------------------------------------------
# Version parsing and comparison (semver_solver)
# ---------------------------------------------------------------------------


def test_version_parse_basic():
    v = Version.parse("1.2.3")
    assert v.release == (1, 2, 3)
    assert v.pre is None and v.post is None and v.dev is None
    assert str(v) == "1.2.3"


def test_version_equal_with_padding():
    assert Version.parse("1.2") == Version.parse("1.2.0")


def test_version_ordering_numeric_not_lexical():
    assert Version.parse("1.9.0") < Version.parse("1.10.0")


def test_version_pre_release_sorts_before_final():
    assert Version.parse("1.0.0a1") < Version.parse("1.0.0")
    assert Version.parse("1.0.0a1") < Version.parse("1.0.0b1") < Version.parse("1.0.0rc1") < Version.parse("1.0.0")


def test_version_post_release_sorts_after_final():
    assert Version.parse("1.0.0") < Version.parse("1.0.0.post1")


def test_version_dev_release_sorts_before_final():
    assert Version.parse("1.0.0.dev1") < Version.parse("1.0.0")


@pytest.mark.parametrize(
    "bad",
    ["", "1.2.x", "v1.2.3", "01.2.3", "1.2.3 ", " 1.2.3", "1..2", None, 3, "1.2.3-rc1"],
)
def test_version_parse_rejects_malformed(bad):
    with pytest.raises(InvalidVersionError):
        Version.parse(bad)


# ---------------------------------------------------------------------------
# Constraint parsing and matching
# ---------------------------------------------------------------------------


def test_parse_constraint_single_clause():
    c = parse_constraint(">=1.0.0")
    assert isinstance(c, Constraint)
    assert c.matches(Version.parse("1.0.0"))
    assert c.matches(Version.parse("2.0.0"))
    assert not c.matches(Version.parse("0.9.0"))


def test_parse_constraint_multiple_anded_clauses():
    c = parse_constraint(">=1.0, <2.0")
    assert c.matches(Version.parse("1.5.0"))
    assert not c.matches(Version.parse("2.0.0"))
    assert not c.matches(Version.parse("0.9.0"))


def test_constraint_equality_and_inequality():
    eq = parse_constraint("==1.2.3")
    assert eq.matches(Version.parse("1.2.3"))
    assert not eq.matches(Version.parse("1.2.4"))
    ne = parse_constraint("!=1.2.3")
    assert not ne.matches(Version.parse("1.2.3"))
    assert ne.matches(Version.parse("1.2.4"))


def test_constraint_compatible_release_two_components():
    # ~=2.2 means >=2.2, ==2.*
    c = parse_constraint("~=2.2")
    assert c.matches(Version.parse("2.2.0"))
    assert c.matches(Version.parse("2.9.9"))
    assert not c.matches(Version.parse("3.0.0"))
    assert not c.matches(Version.parse("2.1.9"))


def test_constraint_compatible_release_three_components():
    # ~=1.4.2 means >=1.4.2, ==1.4.*
    c = parse_constraint("~=1.4.2")
    assert c.matches(Version.parse("1.4.2"))
    assert c.matches(Version.parse("1.4.9"))
    assert not c.matches(Version.parse("1.4.1"))
    assert not c.matches(Version.parse("1.5.0"))


@pytest.mark.parametrize(
    "bad",
    ["", "   ", ">=1.0,", ">=", "1.0", "<>1.0", None, 5, ">= 1.0, ,<2.0"],
)
def test_parse_constraint_rejects_malformed(bad):
    with pytest.raises(InvalidConstraintError):
        parse_constraint(bad)


def test_constraint_tilde_requires_two_components():
    with pytest.raises(InvalidConstraintError):
        parse_constraint("~=1")


# ---------------------------------------------------------------------------
# PackageSpec validation
# ---------------------------------------------------------------------------


def test_package_spec_sorted_versions_highest_first():
    spec = PackageSpec(name="pkg", versions=("1.0.0", "2.0.0", "1.5.0"))
    assert spec.sorted_versions() == ["2.0.0", "1.5.0", "1.0.0"]


def test_package_spec_rejects_empty_versions():
    with pytest.raises(ValueError):
        PackageSpec(name="pkg", versions=())


def test_package_spec_rejects_duplicate_versions():
    with pytest.raises(ValueError):
        PackageSpec(name="pkg", versions=("1.0", "1.0.0"))


def test_package_spec_rejects_blank_name():
    with pytest.raises(ValueError):
        PackageSpec(name="", versions=("1.0.0",))


def test_package_spec_rejects_dependency_for_unknown_version():
    with pytest.raises(ValueError):
        PackageSpec(
            name="pkg",
            versions=("1.0.0",),
            dependencies={"2.0.0": (("other", ">=1.0"),)},
        )


def test_package_spec_rejects_malformed_dependency_constraint():
    with pytest.raises(InvalidConstraintError):
        PackageSpec(
            name="pkg",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("other", "not-a-constraint"),)},
        )


# ---------------------------------------------------------------------------
# solve(): backtracking resolution
# ---------------------------------------------------------------------------


def test_solve_simple_direct_requirement():
    universe = {"a": PackageSpec(name="a", versions=("1.0.0", "2.0.0"))}
    result = solve({"a": ">=1.0.0"}, universe)
    assert result == {"a": "2.0.0"}


def test_solve_picks_highest_compatible_across_transitive_graph():
    universe = {
        "app": PackageSpec(
            name="app",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", ">=1.0,<3.0"),)},
        ),
        "lib": PackageSpec(name="lib", versions=("1.0.0", "2.0.0", "2.5.0", "3.0.0")),
    }
    result = solve({"app": "==1.0.0"}, universe)
    assert result == {"app": "1.0.0", "lib": "2.5.0"}


def test_solve_diamond_conflict_requires_backtracking():
    # app depends on both b and c; b wants lib>=2.0, c wants lib<2.0.
    # The resolver must reconcile both constraints on the single 'lib' pin.
    universe = {
        "app": PackageSpec(
            name="app",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("b", ">=1.0"), ("c", ">=1.0"))},
        ),
        "b": PackageSpec(
            name="b",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", ">=1.5,<2.5"),)},
        ),
        "c": PackageSpec(
            name="c",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", ">=2.0,<3.0"),)},
        ),
        "lib": PackageSpec(name="lib", versions=("1.0.0", "2.0.0", "2.4.0", "3.0.0")),
    }
    result = solve({"app": "==1.0.0"}, universe)
    # Only lib==2.0.0 or lib==2.4.0 satisfy both b and c; highest is 2.4.0.
    assert result["lib"] == "2.4.0"
    assert result["app"] == "1.0.0"
    assert result["b"] == "1.0.0"
    assert result["c"] == "1.0.0"


def test_solve_diamond_requires_backtracking_from_highest_choice():
    # b depends on lib>=1.0 (would normally pick 3.0.0), but c pins lib==1.0.0
    # exactly, forcing the resolver to backtrack b's dependency resolution of
    # lib down to 1.0.0 as well (same package, single pin).
    universe = {
        "app": PackageSpec(
            name="app",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("b", ">=1.0"), ("c", ">=1.0"))},
        ),
        "b": PackageSpec(
            name="b",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", ">=1.0"),)},
        ),
        "c": PackageSpec(
            name="c",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", "==1.0.0"),)},
        ),
        "lib": PackageSpec(name="lib", versions=("1.0.0", "2.0.0", "3.0.0")),
    }
    result = solve({"app": "==1.0.0"}, universe)
    assert result["lib"] == "1.0.0"


def test_solve_unsatisfiable_diamond_raises_with_explanation():
    universe = {
        "app": PackageSpec(
            name="app",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("b", ">=1.0"), ("c", ">=1.0"))},
        ),
        "b": PackageSpec(
            name="b",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", "<2.0"),)},
        ),
        "c": PackageSpec(
            name="c",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("lib", ">=2.0"),)},
        ),
        "lib": PackageSpec(name="lib", versions=("1.0.0", "2.0.0")),
    }
    with pytest.raises(ResolutionError) as excinfo:
        solve({"app": "==1.0.0"}, universe)
    message = str(excinfo.value)
    assert "unsatisfiable" in message
    assert "lib" in message


def test_solve_missing_package_in_universe_raises():
    with pytest.raises(ResolutionError):
        solve({"missing": ">=1.0"}, {})


def test_solve_missing_transitive_dependency_raises():
    universe = {
        "app": PackageSpec(
            name="app",
            versions=("1.0.0",),
            dependencies={"1.0.0": (("ghost", ">=1.0"),)},
        ),
    }
    with pytest.raises(ResolutionError):
        solve({"app": "==1.0.0"}, universe)


def test_solve_is_deterministic_regardless_of_input_order():
    universe = {
        "a": PackageSpec(name="a", versions=("1.0.0", "2.0.0")),
        "b": PackageSpec(name="b", versions=("1.0.0", "2.0.0")),
    }
    r1 = solve({"a": ">=1.0", "b": ">=1.0"}, universe)
    r2 = solve([("b", ">=1.0"), ("a", ">=1.0")], universe)
    assert r1 == r2 == {"a": "2.0.0", "b": "2.0.0"}


def test_solve_rejects_bad_requirements_shape():
    with pytest.raises(ValueError):
        solve("not-a-mapping-or-pairs", {})


def test_solve_rejects_universe_name_mismatch():
    universe = {"wrong": PackageSpec(name="right", versions=("1.0.0",))}
    with pytest.raises(ValueError):
        solve({"right": ">=1.0"}, universe)


def test_solve_compatible_release_constraint_end_to_end():
    universe = {"lib": PackageSpec(name="lib", versions=("2.1.0", "2.2.0", "2.9.9", "3.0.0"))}
    result = solve({"lib": "~=2.2"}, universe)
    assert result == {"lib": "2.9.9"}


# ---------------------------------------------------------------------------
# Lockfile parsing
# ---------------------------------------------------------------------------


def test_parse_lockfile_basic():
    text = f"foo==1.0.0 --hash={HASH_A}\nbar==2.0.0 --hash={HASH_B} --hash={HASH_C}\n"
    pins = parse_lockfile(text)
    assert pins["foo"] == Pin("foo", "1.0.0", (HASH_A,))
    assert pins["bar"] == Pin("bar", "2.0.0", (HASH_B, HASH_C))


def test_parse_lockfile_ignores_blank_and_comment_lines():
    text = "# header\n\nfoo==1.0.0 --hash=%s\n   \n# trailing\n" % HASH_A
    pins = parse_lockfile(text)
    assert list(pins) == ["foo"]


def test_parse_lockfile_handles_continuation():
    text = f"foo==1.0.0 \\\n    --hash={HASH_A} \\\n    --hash={HASH_B}\n"
    pins = parse_lockfile(text)
    assert pins["foo"].hashes == (HASH_A, HASH_B)


def test_parse_lockfile_no_hashes_is_allowed():
    pins = parse_lockfile("foo==1.0.0\n")
    assert pins["foo"].hashes == ()


def test_parse_lockfile_empty_text_is_empty_mapping():
    assert parse_lockfile("") == {}
    assert parse_lockfile("# only comments\n\n") == {}


@pytest.mark.parametrize(
    "bad_line",
    [
        "foo>=1.0.0",
        "==1.0.0",
        "foo==",
        "foo==1.0.0 --hash=",
        "foo==1.0.0 garbage",
        "bad name==1.0.0",
    ],
)
def test_parse_lockfile_rejects_malformed_lines(bad_line):
    with pytest.raises(LockfileParseError):
        parse_lockfile(bad_line + "\n")


def test_parse_lockfile_rejects_duplicate_package():
    with pytest.raises(LockfileParseError):
        parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\nfoo==2.0.0 --hash={HASH_B}\n")


def test_parse_lockfile_rejects_non_string():
    with pytest.raises(LockfileParseError):
        parse_lockfile(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------


def test_compute_drift_added_and_removed():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    candidate = parse_lockfile(f"bar==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    statuses = {(e.name, e.status) for e in entries}
    assert statuses == {("foo", REMOVED), ("bar", ADDED)}
    added = next(e for e in entries if e.name == "bar")
    assert added.baseline_version is None
    assert added.candidate_version == "1.0.0"
    removed = next(e for e in entries if e.name == "foo")
    assert removed.candidate_version is None
    assert removed.baseline_version == "1.0.0"


def test_compute_drift_upgraded_and_downgraded():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\nbar==2.0.0 --hash={HASH_B}\n")
    candidate = parse_lockfile(f"foo==2.0.0 --hash={HASH_A}\nbar==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    by_name = {e.name: e for e in entries}
    assert by_name["foo"].status == UPGRADED
    assert by_name["bar"].status == DOWNGRADED


def test_compute_drift_hash_mismatch_same_version():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    candidate = parse_lockfile(f"foo==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    assert len(entries) == 1
    assert entries[0].status == HASH_MISMATCH
    assert entries[0].baseline_hashes == (HASH_A,)
    assert entries[0].candidate_hashes == (HASH_B,)


def test_compute_drift_unchanged_package_is_omitted():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    candidate = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    assert compute_drift(baseline, candidate) == []


def test_compute_drift_hash_order_does_not_cause_false_mismatch():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A} --hash={HASH_B}\n")
    candidate = parse_lockfile(f"foo==1.0.0 --hash={HASH_B} --hash={HASH_A}\n")
    assert compute_drift(baseline, candidate) == []


def test_compute_drift_sorted_by_name():
    baseline = parse_lockfile("")
    candidate = parse_lockfile(f"zeta==1.0.0 --hash={HASH_A}\nalpha==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    assert [e.name for e in entries] == ["alpha", "zeta"]


def test_compute_drift_rejects_unparseable_version():
    # parse_lockfile accepts any non-empty version text; comparison needs PEP440 syntax.
    baseline = {"foo": Pin("foo", "not-a-version", ())}
    candidate = {"foo": Pin("foo", "1.0.0", ())}
    with pytest.raises(ReconciliationError):
        compute_drift(baseline, candidate)


def test_reconcile_lockfiles_end_to_end():
    baseline_text = f"foo==1.0.0 --hash={HASH_A}\nbar==1.0.0 --hash={HASH_B}\n"
    candidate_text = f"foo==1.1.0 --hash={HASH_A}\nbaz==1.0.0 --hash={HASH_C}\n"
    entries = reconcile_lockfiles(baseline_text, candidate_text)
    statuses = {e.name: e.status for e in entries}
    assert statuses == {"foo": UPGRADED, "bar": REMOVED, "baz": ADDED}


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def test_render_markdown_sorted_and_deterministic():
    baseline = parse_lockfile("")
    candidate = parse_lockfile(f"zeta==1.0.0 --hash={HASH_A}\nalpha==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    report = render_markdown(entries)
    alpha_pos = report.index("alpha")
    zeta_pos = report.index("zeta")
    assert alpha_pos < zeta_pos
    assert report.startswith("| Package | Status |")
    assert "added" in report


def test_render_markdown_empty_entries():
    report = render_markdown([])
    assert "no drift" in report
    assert report.startswith("| Package | Status |")


def test_render_json_sorted_and_roundtrippable():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    candidate = parse_lockfile(f"foo==2.0.0 --hash={HASH_A}\nbar==1.0.0 --hash={HASH_B}\n")
    entries = compute_drift(baseline, candidate)
    report = render_json(entries)
    data = json.loads(report)
    assert [item["name"] for item in data] == ["bar", "foo"]
    foo_item = next(item for item in data if item["name"] == "foo")
    assert foo_item["status"] == UPGRADED
    assert foo_item["baseline_version"] == "1.0.0"
    assert foo_item["candidate_version"] == "2.0.0"
    bar_item = next(item for item in data if item["name"] == "bar")
    assert bar_item["status"] == ADDED
    assert bar_item["baseline_version"] is None
    assert bar_item["candidate_hashes"] == [HASH_B]


def test_render_json_empty_entries_is_empty_array():
    assert json.loads(render_json([])) == []


def test_render_json_is_deterministic_across_calls():
    baseline = parse_lockfile(f"foo==1.0.0 --hash={HASH_A}\n")
    candidate = parse_lockfile(f"foo==2.0.0 --hash={HASH_A}\n")
    entries = compute_drift(baseline, candidate)
    assert render_json(entries) == render_json(list(reversed(entries)))
