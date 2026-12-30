import itertools

import pytest

from repo_ready.d30a_semver_bump_024 import (
    Bump,
    CommitTitle,
    Version,
    bump_for_titles,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)

E_ACUTE = chr(0xE9)
FULLWIDTH_ONE = chr(0xFF11)
LINE_SEPARATOR = chr(0x2028)


# --- parse_version ---------------------------------------------------------


def test_parse_version_full_form_round_trips():
    version = parse_version("1.2.3-rc.1+build.05")
    assert version == Version(1, 2, 3, ("rc", "1"), ("build", "05"))
    assert str(version) == "1.2.3-rc.1+build.05"
    assert version.core == Version(1, 2, 3)


@pytest.mark.parametrize(
    "text",
    ["0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y-z.--", "1.0.0+001", "1.0.0-0a"],
)
def test_parse_version_accepts_spec_examples(text):
    assert str(parse_version(text)) == text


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
        "1.2.3-",
        "1.2.3+",
        "1.2.3-01",
        "1.2.3-rc..1",
        "1.2.3-rc.",
        "1.2.3+a..b",
        "1.2.3-rc_1",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "-1.2.3",
        "1.2.3-" + E_ACUTE,
        FULLWIDTH_ONE + ".2.3",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 1, b"1.2.3", ["1.2.3"]])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_version_constructor_validates_fields():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(True, 0, 0)
    with pytest.raises(TypeError):
        Version(1.0, 0, 0)
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("01",))
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("",))
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc"])
    with pytest.raises(TypeError):
        Version(1, 0, 0, (), (1,))
    with pytest.raises(ValueError):
        Version(1, 0, 0, (), ("a.b",))


def test_large_numbers_are_supported():
    version = parse_version("99999999999999999999.0.0")
    assert version.major == 99999999999999999999


# --- sort_versions ---------------------------------------------------------


def test_sort_versions_follows_spec_precedence():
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
    for permutation in (list(reversed(ordered)), ordered[3:] + ordered[:3]):
        assert [str(v) for v in sort_versions(permutation)] == ordered


def test_sort_versions_is_deterministic_for_build_metadata():
    shuffled = ["1.0.0+b", "1.0.0", Version(1, 0, 0, (), ("a",))]
    for permutation in itertools.permutations(shuffled):
        assert [str(v) for v in sort_versions(permutation)] == ["1.0.0", "1.0.0+a", "1.0.0+b"]


def test_sort_versions_edge_cases():
    assert sort_versions([]) == []
    with pytest.raises(TypeError):
        sort_versions("1.0.0")
    with pytest.raises(TypeError):
        sort_versions([1])
    with pytest.raises(ValueError):
        sort_versions(["1.0"])


# --- parse_commit_title ----------------------------------------------------


def test_parse_commit_title_parts():
    assert parse_commit_title("feat(api)!: drop v1 endpoints") == CommitTitle(
        type="feat", scope="api", breaking=True, description="drop v1 endpoints"
    )
    assert parse_commit_title("Fix: handle empty input") == CommitTitle(
        type="fix", scope=None, breaking=False, description="handle empty input"
    )
    assert parse_commit_title("chore(deps/dev): x").scope == "deps/dev"


@pytest.mark.parametrize(
    ("title", "bump"),
    [
        ("feat: add", Bump.MINOR),
        ("fix: repair", Bump.PATCH),
        ("perf: faster", Bump.PATCH),
        ("docs: typo", Bump.NONE),
        ("chore(ci): bump", Bump.NONE),
        ("docs!: removed page", Bump.MAJOR),
        ("FEAT: shout", Bump.MINOR),
    ],
)
def test_commit_bump_levels(title, bump):
    assert parse_commit_title(title).bump is bump


@pytest.mark.parametrize(
    "title",
    [
        "",
        "feat",
        "feat:",
        "feat: ",
        "feat:add",
        "feat:  add",
        "feat: add ",
        " feat: add",
        "feat : add",
        "feat(): add",
        "feat(a b): add",
        "feat(api: add",
        "feat!!: add",
        "feat(api)(x): add",
        "!feat: add",
        "feat1: add",
        "feat: add\n",
        "feat: add\nmore",
        "feat: add\ttab",
        "feat: a" + LINE_SEPARATOR + "b",
        "BREAKING CHANGE: something",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(ValueError):
        parse_commit_title(title)


@pytest.mark.parametrize("value", [None, 3, b"feat: x"])
def test_parse_commit_title_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_commit_title(value)


# --- bump_for_titles -------------------------------------------------------


def test_bump_for_titles_takes_maximum_regardless_of_order():
    titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
    for permutation in itertools.permutations(titles):
        assert bump_for_titles(permutation) is Bump.MINOR
    assert bump_for_titles(iter(["fix: a", "refactor!: b"])) is Bump.MAJOR


def test_bump_for_titles_empty_is_none():
    assert bump_for_titles([]) is Bump.NONE
    assert bump_for_titles(()) is Bump.NONE


def test_bump_for_titles_reports_bad_record_index():
    with pytest.raises(ValueError, match=r"titles\[1\]"):
        bump_for_titles(["fix: ok", "not conventional"])
    with pytest.raises(TypeError, match=r"titles\[0\]"):
        bump_for_titles([None])
    with pytest.raises(TypeError):
        bump_for_titles("feat: single string")


# --- next_version: releases ------------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["fix!: a"], "2.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.9.9", ["feat!: a"], "1.0.0"),
        ("1.2.3+build.7", ["fix: a"], "1.2.4"),
    ],
)
def test_next_release(current, titles, expected):
    assert str(next_version(current, titles)) == expected


def test_no_releasable_commits_returns_current_unchanged():
    current = parse_version("1.2.3-rc.1+b")
    assert next_version(current, []) is current
    assert next_version(current, ["docs: a", "chore: b"]) is current
    assert next_version("2.0.0", [], channel="rc") == Version(2, 0, 0)


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.3.0-rc.2", ["fix: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat!: a"], "2.0.0"),
        ("1.2.4-beta.1", ["feat: a"], "1.3.0"),
        ("2.0.0-alpha", ["feat!: a"], "2.0.0"),
    ],
)
def test_release_from_prerelease(current, titles, expected):
    assert str(next_version(current, titles)) == expected


# --- next_version: prereleases ---------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "channel", "expected"),
    [
        ("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1"),
        ("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-rc.2", ["feat!: a"], "rc", "2.0.0-rc.1"),
        ("1.2.4-rc.3", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-beta.4", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-alpha", ["fix: a"], "alpha", "1.3.0-alpha.1"),
        ("1.3.0-rc.1+b", ["fix: a"], "rc", "1.3.0-rc.2"),
    ],
)
def test_next_prerelease(current, titles, channel, expected):
    assert str(next_version(current, titles, channel=channel)) == expected


def test_prerelease_must_increase_precedence():
    with pytest.raises(ValueError, match="does not follow"):
        next_version("1.3.0-rc.1", ["fix: a"], channel="beta")
    with pytest.raises(ValueError, match="does not follow"):
        next_version("1.3.0-alpha.beta", ["fix: a"], channel="alpha")
    with pytest.raises(ValueError, match="does not follow"):
        next_version("1.3.0-rc.1.2", ["fix: a"], channel="rc")


@pytest.mark.parametrize("channel", ["", "1", "01", "rc.1", "rc_1", "rc ", "rc\n", E_ACUTE])
def test_invalid_channel_is_rejected(channel):
    with pytest.raises(ValueError, match="channel"):
        next_version("1.0.0", ["fix: a"], channel=channel)


def test_invalid_channel_rejected_even_without_releasable_commits():
    with pytest.raises(ValueError):
        next_version("1.0.0", [], channel="")
    with pytest.raises(TypeError):
        next_version("1.0.0", [], channel=1)


def test_next_version_rejects_bad_inputs():
    with pytest.raises(ValueError):
        next_version("1.0", ["fix: a"])
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])
    with pytest.raises(TypeError):
        next_version((1, 0, 0), ["fix: a"])
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a", "oops"])


def test_next_version_is_deterministic():
    titles = ["fix: a", "feat(ui): b", "docs: c"]
    results = {str(next_version("0.4.1-rc.2", p, channel="rc")) for p in itertools.permutations(titles)}
    assert results == {"0.5.0-rc.1"}
