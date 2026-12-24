import json

import pytest

from repo_ready.lockfile_reconciler_l23_a01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    canonical_name,
    parse_lock,
    reconcile,
)
from repo_ready.semver_solver_l23_a01 import (
    ResolutionError,
    parse_specifier,
    parse_version,
    resolve,
    satisfies,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


# semver solver: parsing and comparison


def test_version_ordering_basics():
    assert parse_version("1.0") == parse_version("1.0.0")
    assert parse_version("1.2") < parse_version("1.10")
    assert parse_version("1.0rc1") < parse_version("1.0")
    assert parse_version("1.0a1") < parse_version("1.0b1") < parse_version("1.0rc1")
    assert parse_version("1.0.post1") > parse_version("1.0")
    assert parse_version("1.0.dev1") < parse_version("1.0a1")


def test_epoch_dominates():
    assert parse_version("1!0.5") > parse_version("9.9")


@pytest.mark.parametrize("bad", ["", "   ", "abc", "1..2", "1.0-x", ".1", "1."])
def test_malformed_version_rejected(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


def test_non_string_version_rejected():
    with pytest.raises(ValueError):
        parse_version(None)


# semver solver: specifiers


def test_compatible_release_two_components():
    spec = parse_specifier("~=2.2")
    assert satisfies(parse_version("2.2"), spec)
    assert satisfies(parse_version("2.9"), spec)
    assert not satisfies(parse_version("3.0"), spec)
    assert not satisfies(parse_version("2.1"), spec)


def test_compatible_release_three_components():
    spec = parse_specifier("~=1.4.5")
    assert satisfies(parse_version("1.4.5"), spec)
    assert satisfies(parse_version("1.4.9"), spec)
    assert not satisfies(parse_version("1.5.0"), spec)
    assert not satisfies(parse_version("1.4.4"), spec)


def test_compatible_release_rejects_single_component():
    with pytest.raises(ValueError):
        parse_specifier("~=2")


def test_comparison_operators():
    v = parse_version("1.5")
    assert satisfies(v, parse_specifier("==1.5"))
    assert not satisfies(v, parse_specifier("!=1.5"))
    assert satisfies(v, parse_specifier(">=1.5,<2"))
    assert satisfies(v, parse_specifier("<=1.5"))
    assert not satisfies(v, parse_specifier(">1.5"))
    assert not satisfies(v, parse_specifier("<1.5"))


def test_empty_specifier_matches_everything():
    assert parse_specifier("") == ()
    assert satisfies(parse_version("0.0.1"), ())


@pytest.mark.parametrize("bad", ["1.0", ">=", ">=1.0,,<2", "=1.0", "~1.0"])
def test_malformed_specifier_rejected(bad):
    with pytest.raises(ValueError):
        parse_specifier(bad)


# semver solver: resolution


def _index(**packages):
    """Build an index: name -> {version: {dep: spec}}."""
    return {name: dict(versions) for name, versions in packages.items()}


def test_resolve_picks_highest_compatible():
    index = _index(
        app={"1.0": {}},
        lib={"1.0": {}, "1.5": {}, "2.0": {}},
    )
    result = resolve({"lib": "~=1.0"}, index)
    assert {k: str(v) for k, v in result.items()} == {"lib": "1.5"}


def test_resolve_transitive_dependencies():
    index = _index(
        a={"1.0": {"b": ">=2"}},
        b={"1.0": {}, "2.0": {"c": "<3"}, "3.0": {}},
        c={"1.0": {}, "2.5": {}},
    )
    result = resolve({"a": ""}, index)
    assert {k: str(v) for k, v in result.items()} == {"a": "1.0", "b": "3.0"}


def test_diamond_conflict_backtracks_to_compatible_version():
    # top needs left and right; right 2.0 needs shared<2, left 2.0 needs shared>=2.
    index = _index(
        top={"1.0": {"left": "", "right": ""}},
        left={"1.0": {"shared": ">=1"}, "2.0": {"shared": ">=2"}},
        right={"1.0": {"shared": "<2"}, "2.0": {"shared": "<2"}},
        shared={"1.0": {}, "2.0": {}},
    )
    result = resolve({"top": ""}, index)
    assert {k: str(v) for k, v in result.items()} == {
        "left": "1.0",
        "right": "2.0",
        "shared": "1.0",
        "top": "1.0",
    }


def test_unsatisfiable_diamond_raises_with_explanation():
    index = _index(
        top={"1.0": {"left": "", "right": ""}},
        left={"1.0": {"shared": ">=2"}},
        right={"1.0": {"shared": "<2"}},
        shared={"1.0": {}, "3.0": {}},
    )
    with pytest.raises(ResolutionError) as info:
        resolve({"top": ""}, index)
    assert "shared" in info.value.explanation


def test_unknown_package_raises():
    with pytest.raises(ResolutionError) as info:
        resolve({"ghost": ""}, {})
    assert "ghost" in info.value.explanation


def test_empty_root_resolves_to_nothing():
    assert resolve({}, {}) == {}


def test_resolve_is_deterministic():
    index = _index(a={"1.0": {"b": ""}, "2.0": {"b": ""}}, b={"1.0": {}, "2.0": {}})
    assert resolve({"a": ""}, index) == resolve({"a": ""}, index)
    assert list(resolve({"b": "", "a": ""}, index)) == ["a", "b"]


# lock parsing and reconciliation


def test_canonical_name():
    assert canonical_name("Foo_Bar.baz") == "foo-bar-baz"
    with pytest.raises(ValueError):
        canonical_name("  ")


def test_parse_lock_with_hashes_and_continuations():
    text = (
        "# header\n"
        "--index-url https://pypi.example/simple\n"
        f"Flask==2.0.1 --hash={H1} \\\n"
        f"    --hash={H2}\n"
        "pluggy==1.6.0  # trailing\n"
    )
    pins = parse_lock(text)
    assert sorted(pins) == ["flask", "pluggy"]
    assert pins["flask"].version == "2.0.1"
    assert pins["flask"].hashes == tuple(sorted([H1, H2]))
    assert pins["pluggy"].hashes == ()


def test_parse_lock_rejects_non_exact_pin():
    with pytest.raises(ValueError):
        parse_lock("requests>=2.0\n")


def test_parse_lock_rejects_duplicate_pin():
    with pytest.raises(ValueError):
        parse_lock("flask==1.0\nFlask==1.0\n")


def test_reconcile_clean():
    report = reconcile(f"flask==1.0 --hash={H1}\n", {"flask": "1.0"}, {"flask": [H1]})
    assert report.clean
    assert report.entries == ()
    assert report.to_markdown() == "# Lockfile drift report\n\nNo drift detected.\n"


def test_reconcile_added_removed_upgraded_downgraded():
    lock = "alpha==1.0\nbravo==2.0\ncharlie==3.0\n"
    report = reconcile(lock, {"alpha": "1.5", "charlie": "2.9", "delta": "0.1"})
    kinds = [(e.name, e.kind) for e in report.entries]
    assert kinds == [
        ("alpha", UPGRADED),
        ("bravo", REMOVED),
        ("charlie", DOWNGRADED),
        ("delta", ADDED),
    ]
    alpha = report.entries[0]
    assert (alpha.locked, alpha.resolved, alpha.detail) == ("1.0", "1.5", "1.0 -> 1.5")
    bravo = report.entries[1]
    assert (bravo.locked, bravo.resolved) == ("2.0", None)
    delta = report.entries[3]
    assert (delta.locked, delta.resolved) == (None, "0.1")


def test_reconcile_hash_mismatch_detected():
    report = reconcile(
        f"flask==1.0 --hash={H1}\n",
        {"flask": "1.0"},
        {"flask": [H2]},
    )
    assert [(e.name, e.kind) for e in report.entries] == [("flask", HASH_MISMATCH)]
    assert report.by_kind(HASH_MISMATCH)[0].detail == "hash digests differ from the lock file"


def test_reconcile_hash_not_compared_when_version_changed():
    report = reconcile(f"flask==1.0 --hash={H1}\n", {"flask": "1.1"}, {"flask": [H2]})
    assert [e.kind for e in report.entries] == [UPGRADED]


def test_reconcile_ignores_unknown_hashes():
    report = reconcile(f"flask==1.0 --hash={H1}\n", {"flask": "1.0"})
    assert report.clean


def test_reconcile_rejects_duplicate_resolved_names():
    with pytest.raises(ValueError):
        reconcile("", {"Flask": "1.0", "flask": "1.0"})


# report rendering


def test_markdown_rendering_is_sorted_and_escaped():
    report = reconcile("zeta==1.0\nalpha==1.0\n", {"zeta": "2.0", "beta": "1.0"})
    md = report.to_markdown()
    lines = md.splitlines()
    assert lines[0] == "# Lockfile drift report"
    assert lines[1] == ""
    assert lines[2] == "| Package | Change | Locked | Resolved | Detail |"
    assert lines[3] == "| --- | --- | --- | --- | --- |"
    rows = lines[4:]
    assert [row.split(" | ")[0].lstrip("| ") for row in rows] == ["alpha", "beta", "zeta"]
    assert rows[0] == "| alpha | removed | 1.0 | - | alpha==1.0 is no longer resolved |"
    assert rows[1] == "| beta | added | - | 1.0 | beta==1.0 is not in the lock file |"


def test_json_rendering_is_parseable_and_sorted():
    report = reconcile("zeta==1.0\n", {"alpha": "0.1"})
    data = json.loads(report.to_json())
    assert data["clean"] is False
    assert [e["name"] for e in data["entries"]] == ["alpha", "zeta"]
    assert data["entries"][0] == {
        "name": "alpha",
        "kind": "added",
        "locked": None,
        "resolved": "0.1",
        "detail": "alpha==0.1 is not in the lock file",
    }
    assert report.to_json() == reconcile("zeta==1.0\n", {"alpha": "0.1"}).to_json()
