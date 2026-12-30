import pytest

from repo_ready.d30b_semver_bump_184 import (
    Bump,
    Commit,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


# --- parse_version ---------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30", Version(10, 20, 30)),
        ("1.0.0-alpha", Version(1, 0, 0, ("alpha",))),
        ("1.0.0-rc.1", Version(1, 0, 0, ("rc", "1"))),
        ("1.0.0-0.3.7", Version(1, 0, 0, ("0", "3", "7"))),
        ("1.0.0-x-y.0a", Version(1, 0, 0, ("x-y", "0a"))),
        ("1.0.0+build.007", Version(1, 0, 0, (), ("build", "007"))),
        ("1.0.0-beta.2+exp.sha.5114f85", Version(1, 0, 0, ("beta", "2"), ("exp", "sha", "5114f85"))),
        ("99999999999999999999.0.0", Version(99999999999999999999, 0, 0)),
    ],
)
def test_parse_version_valid(text, expected):
    version = parse_version(text)
    assert version == expected
    assert str(version) == text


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
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-rc..1",
        "1.2.3-rc.",
        "1.2.3-.rc",
        "1.2.3-01",
        "1.2.3-rc.01",
        "1.2.3+build..1",
        "1.2.3-rc_1",
        "1.2.3-rc+",
        "a.b.c",
        "1.2.\N{ARABIC-INDIC DIGIT THREE}",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", Version(1, 2, 3)])
def test_parse_version_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_version(value)


# --- Version ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"major": -1, "minor": 0, "patch": 0}, ValueError),
        ({"major": 0, "minor": -1, "patch": 0}, ValueError),
        ({"major": 0, "minor": 0, "patch": -1}, ValueError),
        ({"major": True, "minor": 0, "patch": 0}, TypeError),
        ({"major": 1.0, "minor": 0, "patch": 0}, TypeError),
        ({"major": "1", "minor": 0, "patch": 0}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("a.b",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "build": ("",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "build": ("a+b",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "build": "abc"}, TypeError),
    ],
)
def test_version_rejects_invalid_fields(kwargs, error):
    with pytest.raises(error):
        Version(**kwargs)


def test_version_precedence_follows_semver_spec():
    ordered = [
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
    versions = [parse_version(text) for text in ordered]
    assert sorted(reversed(versions)) == versions
    for lower, higher in zip(versions, versions[1:]):
        assert lower < higher
        assert lower <= higher
        assert higher > lower
        assert higher >= lower


def test_version_precedence_ignores_build_metadata():
    a, b = parse_version("1.0.0+a"), parse_version("1.0.0+b")
    assert not a < b and not b < a
    assert a <= b and a >= b
    assert a != b


def test_version_comparison_with_other_types_is_unsupported():
    with pytest.raises(TypeError):
        Version(1, 0, 0) < "1.0.1"


# --- parse_commit_title ----------------------------------------------------


@pytest.mark.parametrize(
    "title, expected",
    [
        ("feat: add exporter", Commit("feat", "add exporter")),
        ("fix(parser): handle CRLF", Commit("fix", "handle CRLF", scope="parser")),
        ("feat(api)!: drop v1", Commit("feat", "drop v1", scope="api", breaking=True)),
        ("chore!: drop python 3.8", Commit("chore", "drop python 3.8", breaking=True)),
        ("FEAT: shout", Commit("feat", "shout")),
        ("docs(ci/release-v2.x): x", Commit("docs", "x", scope="ci/release-v2.x")),
        ("perf: a  b", Commit("perf", "a  b")),
    ],
)
def test_parse_commit_title_valid(title, expected):
    assert parse_commit_title(title) == expected


@pytest.mark.parametrize(
    "title",
    [
        "",
        "add exporter",
        "feat:",
        "feat: ",
        "feat:add",
        "feat:  add",
        "feat: add ",
        "feat: add\n",
        "feat: add\nmore",
        "feat: a\tb",
        "feat: a\x00b",
        "feat: a\x85b",
        "feat: a\N{LINE SEPARATOR}b",
        " feat: add",
        "feat : add",
        "feat(): add",
        "feat(a b): add",
        "feat(api: add",
        "feat(api)(x): add",
        "feat!!: add",
        "feat(api) !: add",
        "fe-at: add",
        "1feat: add",
        "BREAKING CHANGE: something",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(ValueError):
        parse_commit_title(title)


@pytest.mark.parametrize("value", [None, 1, b"feat: x", ["feat: x"]])
def test_parse_commit_title_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_commit_title(value)


@pytest.mark.parametrize(
    "title, bump",
    [
        ("feat: x", Bump.MINOR),
        ("fix: x", Bump.PATCH),
        ("perf: x", Bump.PATCH),
        ("docs: x", Bump.NONE),
        ("chore(deps): x", Bump.NONE),
        ("docs!: x", Bump.MAJOR),
        ("fix(core)!: x", Bump.MAJOR),
    ],
)
def test_commit_bump(title, bump):
    assert parse_commit_title(title).bump is bump


# --- bump_level ------------------------------------------------------------


def test_bump_level_empty_is_none():
    assert bump_level([]) is Bump.NONE
    assert bump_level(iter(())) is Bump.NONE


def test_bump_level_takes_strongest_regardless_of_order():
    titles = ["docs: a", "fix: b", "feat: c", "fix!: d", "chore: e"]
    assert bump_level(titles) is Bump.MAJOR
    assert bump_level(reversed(titles)) is Bump.MAJOR
    assert bump_level(["fix: a", "feat: b"]) is Bump.MINOR
    assert bump_level(["feat: b", "fix: a"]) is Bump.MINOR
    assert bump_level(["docs: a", "fix: b"]) is Bump.PATCH


def test_bump_level_reports_malformed_index():
    with pytest.raises(ValueError, match="commit 1"):
        bump_level(["feat: ok", "not conventional"])


@pytest.mark.parametrize("titles", ["feat: x", b"feat: x", None, 5])
def test_bump_level_rejects_non_iterable_of_strings(titles):
    with pytest.raises(TypeError):
        bump_level(titles)


def test_bump_level_rejects_non_string_item():
    with pytest.raises(TypeError):
        bump_level(["feat: x", None])


# --- next_version: releases ------------------------------------------------


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a"], "1.3.0"),
        ("1.2.3", ["feat!: a"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b"], "1.3.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.9.9", ["feat!: a"], "1.0.0"),
        ("1.2.3+build.5", ["fix: a"], "1.2.4"),
    ],
)
def test_next_version_release(current, titles, expected):
    assert str(next_version(current, titles)) == expected


def test_next_version_accepts_version_instance():
    assert next_version(Version(1, 0, 0), ["feat: a"]) == Version(1, 1, 0)


@pytest.mark.parametrize("titles", [[], ["docs: a", "chore: b", "ci: c"]])
def test_next_version_without_relevant_commits_is_unchanged(titles):
    assert next_version("1.2.3-rc.1", titles) == parse_version("1.2.3-rc.1")
    assert next_version("1.2.3", titles, prerelease="rc") == Version(1, 2, 3)


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
        ("1.2.3-rc.1", ["feat!: a"], "2.0.0"),
        ("1.2.0-rc.1", ["feat: a"], "1.2.0"),
        ("1.2.0-rc.1", ["feat!: a"], "2.0.0"),
        ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),
        ("2.0.0-beta+sha.1", ["fix: a"], "2.0.0"),
    ],
)
def test_next_version_graduates_prerelease(current, titles, expected):
    assert str(next_version(current, titles)) == expected


# --- next_version: prereleases ---------------------------------------------


@pytest.mark.parametrize(
    "current, titles, label, expected",
    [
        ("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1"),
        ("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-beta.4", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-rc.2", ["feat!: a"], "rc", "2.0.0-rc.1"),
        ("1.3.1-rc.2", ["feat: a"], "rc", "1.4.0-rc.1"),
        ("2.0.0-rc.2+build.1", ["feat!: a"], "rc", "2.0.0-rc.3"),
        ("1.3.0-0", ["fix: a"], "rc", "1.3.0-rc.1"),
    ],
)
def test_next_version_prerelease(current, titles, label, expected):
    assert str(next_version(current, titles, prerelease=label)) == expected


def test_next_version_result_is_always_greater():
    current = parse_version("1.3.0-rc.1")
    for titles in (["fix: a"], ["feat: a"], ["feat!: a"]):
        for label in (None, "rc", "zeta"):
            assert next_version(current, titles, prerelease=label) > current


@pytest.mark.parametrize(
    "current, label",
    [
        ("1.3.0-rc.1", "beta"),
        ("1.3.0-rc.1.x", "rc"),
    ],
)
def test_next_version_rejects_prerelease_that_sorts_lower(current, label):
    with pytest.raises(ValueError, match="would not be greater"):
        next_version(current, ["fix: a"], prerelease=label)


@pytest.mark.parametrize("label", ["", "1", "rc.1", "r_c", "-rc", "rc\n", " rc", "rc "])
def test_next_version_rejects_invalid_label(label):
    with pytest.raises(ValueError, match="invalid prerelease label"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


@pytest.mark.parametrize("label", [1, b"rc", ["rc"]])
def test_next_version_rejects_non_string_label(label):
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=label)


@pytest.mark.parametrize("current", [None, 1, (1, 0, 0)])
def test_next_version_rejects_bad_current_type(current):
    with pytest.raises(TypeError):
        next_version(current, ["fix: a"])


@pytest.mark.parametrize("current", ["v1.0.0", "1.0", "1.0.0\n", ""])
def test_next_version_rejects_malformed_current(current):
    with pytest.raises(ValueError):
        next_version(current, ["fix: a"])


def test_next_version_rejects_malformed_titles():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["feat: ok", "oops"])
    with pytest.raises(TypeError):
        next_version("1.0.0", "feat: ok")


def test_next_version_is_deterministic():
    titles = ["fix: a", "feat(x): b", "docs: c"]
    results = {str(next_version("1.2.3", list(titles), prerelease="rc")) for _ in range(5)}
    assert results == {"1.3.0-rc.1"}
