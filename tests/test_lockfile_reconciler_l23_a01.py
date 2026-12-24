import json

import pytest

from repo_ready.lockfile_reconciler_l23_a01 import (
    LockfileError,
    LockPin,
    parse_lockfile,
    reconcile_lockfiles,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifierError,
    InvalidVersionError,
    Specifier,
    SpecifierSet,
    UnsatisfiableError,
    canonicalize_name,
    parse_version,
    resolve,
)


def v(text):
    return parse_version(text)


# PEP 440 parsing and ordering


def test_trailing_zeros_are_insignificant():
    assert v("1.0") == v("1.0.0")
    assert v("1.0") < v("1.0.1")
    assert v("1.10") > v("1.9")


def test_pre_post_dev_ordering():
    assert v("1.0.dev1") < v("1.0a1") < v("1.0a2") < v("1.0b1") < v("1.0rc1") < v("1.0")
    assert v("1.0") < v("1.0.post1") < v("1.0.post2") < v("1.0.1")
    assert v("1.0.post1.dev2") < v("1.0.post1")


def test_epoch_dominates():
    assert v("1!0.1") > v("9.9.9")


def test_spelling_variants_normalise():
    assert str(v("1.0-RC1")) == "1.0rc1"
    assert str(v("1.0.alpha3")) == "1.0a3"
    assert str(v("1.0-1")) == "1.0.post1"
    assert str(v("2!1.0.post2.dev3")) == "2!1.0.post2.dev3"


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..0", "1.0+local", "1.0.x", "v"])
def test_invalid_versions_rejected(bad):
    with pytest.raises(InvalidVersionError):
        parse_version(bad)


def test_non_string_version_rejected():
    with pytest.raises(InvalidVersionError):
        parse_version(None)


def test_prerelease_flag():
    assert v("1.0rc1").is_prerelease is True
    assert v("1.0.dev0").is_prerelease is True
    assert v("1.0.post1").is_prerelease is False


def test_canonicalize_name():
    assert canonicalize_name("Foo_Bar.baz") == "foo-bar-baz"
    assert canonicalize_name("a--b__c") == "a-b-c"
    with pytest.raises(ValueError):
        canonicalize_name("  ")


# Specifiers


def test_basic_operators():
    assert SpecifierSet.parse("==1.5").contains("1.5.0")
    assert not SpecifierSet.parse("==1.5").contains("1.6")
    assert SpecifierSet.parse("!=1.5").contains("1.6")
    assert not SpecifierSet.parse("!=1.5").contains("1.5")
    assert SpecifierSet.parse(">=1.0").contains("1.0")
    assert SpecifierSet.parse("<=1.0").contains("1.0")
    assert not SpecifierSet.parse("<1.0").contains("1.0")
    assert SpecifierSet.parse(">1.0").contains("1.0.1")


def test_exclusive_bounds_skip_same_version_variants():
    assert not Specifier(">", v("1.0")).contains(v("1.0.post1"))
    assert not Specifier("<", v("2.0")).contains(v("2.0a1"))
    assert Specifier("<", v("2.0")).contains(v("1.9"))


def test_comma_is_conjunction():
    spec = SpecifierSet.parse(">=1.0, <2.0")
    assert spec.contains("1.5")
    assert not spec.contains("2.0")
    assert not spec.contains("0.9")


def test_compatible_release_three_segments():
    spec = SpecifierSet.parse("~=1.4.5")
    assert spec.contains("1.4.5")
    assert spec.contains("1.4.9")
    assert not spec.contains("1.4.4")
    assert not spec.contains("1.5.0")
    assert not spec.contains("2.0")


def test_compatible_release_two_segments():
    spec = SpecifierSet.parse("~=1.4")
    assert spec.contains("1.9")
    assert spec.contains("1.4")
    assert not spec.contains("2.0")
    assert not spec.contains("1.3")


def test_compatible_release_needs_two_segments():
    with pytest.raises(InvalidSpecifierError):
        SpecifierSet.parse("~=1")


def test_prereleases_need_a_prerelease_clause():
    assert not SpecifierSet.parse(">=1.0").contains("2.0a1")
    assert SpecifierSet.parse(">=1.0.dev0").contains("1.0a1")
    assert SpecifierSet.parse(">=1.0.dev0").contains("1.0.dev0")


def test_empty_specifier_set_matches_final_releases_only():
    spec = SpecifierSet.parse("")
    assert spec.contains("1.0")
    assert not spec.contains("1.0a1")


@pytest.mark.parametrize(
    "bad",
    ["==", ">=", "1.0", ">=1.0,,<2", ">=foo", "===1.0", "~1.0", "=1.0"],
)
def test_malformed_specifier_sets(bad):
    with pytest.raises(InvalidSpecifierError):
        SpecifierSet.parse(bad)


def test_specifier_set_rejects_non_string():
    with pytest.raises(InvalidSpecifierError):
        SpecifierSet.parse(None)


# Resolution


def test_selects_highest_compatible_version():
    index = {"a": {"1.0": {}, "2.0": {}, "3.0": {}}}
    assert resolve({"a": ">=1.0,<3.0"}, index) == {"a": "2.0"}


def test_transitive_dependencies_are_resolved():
    index = {
        "a": {"1.0": {"b": ">=2"}},
        "b": {"1.0": {}, "2.0": {}},
    }
    assert resolve({"a": ""}, index) == {"a": "1.0", "b": "2.0"}


def test_diamond_conflict_backtracks_to_compatible_versions():
    index = {
        "a": {"1.0": {"c": "==1.0"}, "2.0": {"c": "==2.0"}},
        "b": {"1.0": {"c": "==1.0"}},
        "c": {"1.0": {}, "2.0": {}},
    }
    assert resolve({"a": "", "b": ""}, index) == {"a": "1.0", "b": "1.0", "c": "1.0"}


def test_unsatisfiable_requirement_is_explained():
    index = {"a": {"1.0": {}}}
    with pytest.raises(UnsatisfiableError) as info:
        resolve({"a": ">=2"}, index)
    assert info.value.package == "a"
    assert info.value.explanation == "no version of a satisfies >=2 (from the requirements)"


def test_conflicting_transitive_requirements_are_explained():
    index = {
        "a": {"1.0": {"c": ">=2"}},
        "b": {"1.0": {"c": "<2"}},
        "c": {"1.0": {}, "2.0": {}},
    }
    with pytest.raises(UnsatisfiableError) as info:
        resolve({"a": "", "b": ""}, index)
    assert info.value.package == "c"
    assert info.value.explanation == "no version of c satisfies >=2 (from a 1.0); <2 (from b 1.0)"


def test_package_missing_from_index_is_explained():
    with pytest.raises(UnsatisfiableError) as info:
        resolve({"zzz": ""}, {})
    assert info.value.explanation == "no versions of zzz are available in the index"


def test_resolution_result_is_sorted_by_name():
    index = {"zeta": {"1.0": {}}, "alpha": {"1.0": {}}}
    assert list(resolve({"zeta": "", "alpha": ""}, index)) == ["alpha", "zeta"]


def test_malformed_index_is_rejected():
    with pytest.raises(InvalidVersionError):
        resolve({"a": ""}, {"a": {"not-a-version": {}}})
    with pytest.raises(TypeError):
        resolve(["a"], {})


# Lockfile parsing


def test_parse_lockfile_pins_and_hashes():
    text = (
        "# header\n"
        "--index-url https://example.invalid/simple\n"
        "Foo_Bar==1.0 --hash=sha256:bb --hash=sha256:aa\n"
        "baz==2.0\\\n"
        "    --hash=sha256:cc\n"
    )
    pins = parse_lockfile(text)
    assert list(pins) == ["foo-bar", "baz"]
    assert pins["foo-bar"] == LockPin("foo-bar", "1.0", ("sha256:aa", "sha256:bb"))
    assert pins["baz"] == LockPin("baz", "2.0", ("sha256:cc",))


def test_parse_empty_lockfile():
    assert parse_lockfile("") == {}
    assert parse_lockfile("# only a comment\n") == {}


@pytest.mark.parametrize(
    "text",
    [
        "flask>=1.0\n",
        "a==1.0\na==1.0\n",
        "a==\n",
        "a==1..0\n",
        "a==1.0 --hash=\n",
    ],
)
def test_malformed_lockfile_lines(text):
    with pytest.raises(LockfileError):
        parse_lockfile(text)


def test_lockfile_rejects_non_string():
    with pytest.raises(LockfileError):
        parse_lockfile(None)


# Drift classification

BASELINE = "a==1.0\nb==2.0\nc==3.0 --hash=sha256:x\nd==4.0\n"
CURRENT = "a==1.1\nb==1.9\nc==3.0 --hash=sha256:y\ne==5.0\n"


def test_drift_kinds_for_mixed_changes():
    report = reconcile_lockfiles(BASELINE, CURRENT)
    assert report.clean is False
    assert [(e.name, e.kind) for e in report.entries] == [
        ("a", "upgraded"),
        ("b", "downgraded"),
        ("c", "hash_mismatched"),
        ("d", "removed"),
        ("e", "added"),
    ]
    assert report.counts == {
        "added": 1,
        "removed": 1,
        "upgraded": 1,
        "downgraded": 1,
        "hash_mismatched": 1,
    }
    upgraded = report.entries[0]
    assert (upgraded.old_version, upgraded.new_version) == ("1.0", "1.1")
    removed = report.entries[3]
    assert (removed.old_version, removed.new_version) == ("4.0", None)
    added = report.entries[4]
    assert (added.old_version, added.new_version) == (None, "5.0")


def test_hash_mismatch_reports_both_digest_sets():
    report = reconcile_lockfiles(BASELINE, CURRENT)
    mismatch = report.entries[2]
    assert mismatch.kind == "hash_mismatched"
    assert mismatch.old_hashes == ("sha256:x",)
    assert mismatch.new_hashes == ("sha256:y",)


def test_identical_lockfiles_are_clean():
    report = reconcile_lockfiles(BASELINE, BASELINE)
    assert report.clean is True
    assert report.entries == ()


def test_version_comparison_uses_pep440_order():
    report = reconcile_lockfiles("a==1.10\n", "a==1.9\n")
    assert [(e.name, e.kind) for e in report.entries] == [("a", "downgraded")]


def test_hash_added_to_unhashed_pin_is_a_mismatch():
    report = reconcile_lockfiles("a==1.0\n", "a==1.0 --hash=sha256:z\n")
    assert [e.kind for e in report.entries] == ["hash_mismatched"]


# Report rendering


def test_markdown_report_is_exact_and_sorted():
    report = reconcile_lockfiles(BASELINE, CURRENT)
    expected = "\n".join(
        [
            "# Lockfile drift report",
            "",
            "| Kind | Count |",
            "| --- | --- |",
            "| added | 1 |",
            "| removed | 1 |",
            "| upgraded | 1 |",
            "| downgraded | 1 |",
            "| hash_mismatched | 1 |",
            "",
            "| Package | Kind | Old version | New version |",
            "| --- | --- | --- | --- |",
            "| a | upgraded | 1.0 | 1.1 |",
            "| b | downgraded | 2.0 | 1.9 |",
            "| c | hash_mismatched | 3.0 | 3.0 |",
            "| d | removed | 4.0 | - |",
            "| e | added | - | 5.0 |",
            "",
        ]
    )
    assert render_markdown(report) == expected


def test_markdown_clean_report():
    text = render_markdown(reconcile_lockfiles(BASELINE, BASELINE))
    assert "| added | 0 |" in text
    assert text.endswith("No drift detected.\n")
    assert "| Package |" not in text


def test_json_report_structure_and_determinism():
    report = reconcile_lockfiles(BASELINE, CURRENT)
    rendered = render_json(report)
    assert rendered == render_json(reconcile_lockfiles(BASELINE, CURRENT))
    data = json.loads(rendered)
    assert data["clean"] is False
    assert data["counts"]["added"] == 1
    assert [entry["name"] for entry in data["entries"]] == ["a", "b", "c", "d", "e"]
    assert data["entries"][0] == {
        "name": "a",
        "kind": "upgraded",
        "old_version": "1.0",
        "new_version": "1.1",
        "old_hashes": [],
        "new_hashes": [],
    }
    assert rendered.startswith('{\n  "clean": false,\n  "counts": {')


def test_json_clean_report():
    data = json.loads(render_json(reconcile_lockfiles(BASELINE, BASELINE)))
    assert data["clean"] is True
    assert data["entries"] == []
    assert set(data["counts"].values()) == {0}
