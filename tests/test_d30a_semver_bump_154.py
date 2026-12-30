import dataclasses

import pytest

from repo_ready.d30a_semver_bump_154 import (
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


# --- parse_version ---------------------------------------------------------


def test_parse_full_version_round_trips():
    version = parse_version("1.2.3-rc.1.x-y+build.007")
    assert version == Version(1, 2, 3, ("rc", "1", "x-y"), ("build", "007"))
    assert str(version) == "1.2.3-rc.1.x-y+build.007"


def test_parse_boundary_values():
    assert parse_version("0.0.0") == Version(0, 0, 0)
    big = 10**30
    assert parse_version(f"{big}.0.{big}") == Version(big, 0, big)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-rc..1",
        "1.2.3-rc.",
        "1.2.3-.rc",
        "1.2.3-01",
        "1.2.3-rc.01",
        "1.2.3+build..1",
        "1.2.3-rc_1",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "1.2.3-rc.1\n",
        "1.٢.3",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", ("1", "2", "3")])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(SemverBumpError, match="must be a string"):
        parse_version(value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"major": -1, "minor": 0, "patch": 0},
        {"major": 0, "minor": True, "patch": 0},
        {"major": 0, "minor": 0, "patch": 1.0},
        {"major": 0, "minor": 0, "patch": "1"},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)},
        {"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)},
        {"major": 1, "minor": 0, "patch": 0, "build": ("ok\n",)},
    ],
)
def test_version_constructor_validates(kwargs):
    with pytest.raises(SemverBumpError):
        Version(**kwargs)


def test_version_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        parse_version("1.0.0").major = 2


def test_error_is_value_error():
    assert issubclass(SemverBumpError, ValueError)


# --- ordering --------------------------------------------------------------


def test_sort_versions_follows_semver_spec_example():
    expected = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "2.0.0",
    ]
    shuffled = [expected[i] for i in (7, 3, 10, 0, 5, 9, 1, 8, 6, 2, 4)]
    result = sort_versions(parse_version(v) for v in shuffled)
    assert [str(v) for v in result] == expected


def test_sort_versions_breaks_build_ties_deterministically():
    texts = ["1.0.0+b", "1.0.0", "1.0.0+a"]
    for order in (texts, list(reversed(texts))):
        result = sort_versions(parse_version(v) for v in order)
        assert [str(v) for v in result] == ["1.0.0", "1.0.0+a", "1.0.0+b"]


def test_sort_versions_empty_and_invalid():
    assert sort_versions([]) == []
    with pytest.raises(SemverBumpError):
        sort_versions(["1.0.0"])


def test_precedence_ignores_build_metadata():
    a = parse_version("1.0.0+a")
    b = parse_version("1.0.0+b")
    assert a.precedence_key() == b.precedence_key()
    assert a != b


# --- parse_commit_title ----------------------------------------------------


def test_parse_commit_title_full():
    commit = parse_commit_title("feat(api/v2)!: drop legacy endpoint")
    assert commit == ConventionalCommit("feat", "api/v2", True, "drop legacy endpoint")
    assert commit.level is BumpLevel.MAJOR


@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("feat: add flag", BumpLevel.MINOR),
        ("fix(cli): handle empty args", BumpLevel.PATCH),
        ("perf: faster parse", BumpLevel.PATCH),
        ("docs: typo", BumpLevel.NONE),
        ("chore(deps): bump x", BumpLevel.NONE),
        ("chore!: drop python 3.10", BumpLevel.MAJOR),
    ],
)
def test_commit_levels(title, level):
    assert parse_commit_title(title).level is level


@pytest.mark.parametrize(
    "title",
    [
        "",
        "feat",
        "feat:",
        "feat: ",
        "feat:add",
        "feat:  leading space",
        "feat: trailing space ",
        "feat: ok\n",
        "feat: line one\nline two",
        "feat: tab\tinside",
        "Feat: capital type",
        "feat(): empty scope",
        "feat(a b): space in scope",
        "feat(scope: unclosed",
        "feat!(scope): wrong order",
        "feat !: space before bang",
        " feat: leading",
        "feat-x: dash type",
        "add something",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(SemverBumpError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_string():
    with pytest.raises(SemverBumpError, match="must be a string"):
        parse_commit_title(None)


# --- bump_level ------------------------------------------------------------


def test_bump_level_empty_is_none():
    assert bump_level([]) is BumpLevel.NONE


def test_bump_level_takes_highest_regardless_of_order():
    titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
    assert bump_level(titles) is BumpLevel.MINOR
    assert bump_level(reversed(titles)) is BumpLevel.MINOR
    assert bump_level(["fix: a", "refactor!: b", "feat: c"]) is BumpLevel.MAJOR


def test_bump_level_reports_malformed_index():
    with pytest.raises(SemverBumpError, match=r"titles\[1\]"):
        bump_level(["fix: ok", "not conventional"])


@pytest.mark.parametrize("titles", ["feat: x", b"feat: x"])
def test_bump_level_rejects_single_string(titles):
    with pytest.raises(SemverBumpError, match="not a single string"):
        bump_level(titles)


def test_bump_level_rejects_non_string_item():
    with pytest.raises(SemverBumpError, match=r"titles\[0\]"):
        bump_level([42])


# --- next_version ----------------------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat!: a"], "2.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.9.9", ["feat: a"], "0.10.0"),
        ("1.2.3+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_release_version(current, titles, expected):
    assert str(next_version(current, titles)) == expected


def test_no_release_commits_returns_current_unchanged():
    current = parse_version("1.2.3-rc.1+meta")
    assert next_version(current, []) is current
    assert next_version("1.2.3", ["docs: a", "chore: b"]) == parse_version("1.2.3")
    assert next_version("1.2.3", ["docs: a"], prerelease="rc") == parse_version("1.2.3")


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.0.0-rc.2", ["fix: a"], "1.0.0"),
        ("1.0.0-rc.2", ["feat: a"], "1.0.0"),
        ("1.0.0-rc.2", ["feat!: a"], "1.0.0"),
        ("1.2.0-rc.1", ["feat: a"], "1.2.0"),
        ("1.2.0-rc.1", ["feat!: a"], "2.0.0"),
        ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
        ("1.2.3-rc.1", ["feat!: a"], "2.0.0"),
    ],
)
def test_release_from_prerelease(current, titles, expected):
    assert str(next_version(current, titles)) == expected


@pytest.mark.parametrize(
    ("current", "titles", "label", "expected"),
    [
        ("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1"),
        ("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("2.0.0-rc.1", ["fix: a"], "rc", "2.0.0-rc.2"),
        ("2.0.0-rc.9", ["feat!: a"], "rc", "2.0.0-rc.10"),
        ("2.0.0-rc", ["fix: a"], "rc", "2.0.0-rc.1"),
        ("2.0.0-beta.3", ["fix: a"], "rc", "2.0.0-rc.1"),
        ("1.2.3-rc.4", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("1.2.0-rc.4", ["feat!: a"], "rc", "2.0.0-rc.1"),
    ],
)
def test_prerelease_versions(current, titles, label, expected):
    assert str(next_version(current, titles, prerelease=label)) == expected


def test_prerelease_must_advance():
    with pytest.raises(SemverBumpError, match="would not advance"):
        next_version("2.0.0-rc.1", ["fix: a"], prerelease="beta")


@pytest.mark.parametrize("label", ["", "1", "rc.1", "rc_1", "-rc", "rc\n", " rc", 5, b"rc"])
def test_invalid_prerelease_label(label):
    with pytest.raises(SemverBumpError, match="invalid prerelease label"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


def test_next_version_rejects_bad_inputs():
    with pytest.raises(SemverBumpError, match="invalid semantic version"):
        next_version("1.0", ["fix: a"])
    with pytest.raises(SemverBumpError, match="must be a string"):
        next_version(None, ["fix: a"])
    with pytest.raises(SemverBumpError, match=r"titles\[0\]"):
        next_version("1.0.0", ["fix:a"])


def test_next_version_is_deterministic():
    titles = ["feat(x): a", "fix: b", "docs: c"]
    results = {
        str(next_version("3.4.5-beta.2", order, prerelease="beta"))
        for order in (titles, titles[::-1])
    }
    assert results == {"3.5.0-beta.1"}
