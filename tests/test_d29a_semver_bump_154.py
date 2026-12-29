"""Unit tests for repo_ready.d29a_semver_bump_154."""

import dataclasses

import pytest

from repo_ready.d29a_semver_bump_154 import (
    BumpResult,
    ConventionalCommit,
    SemVer,
    next_version,
    parse_commit_title,
    parse_version,
)

# ---------- parse_version: happy paths and strictness ----------


def test_parse_version_plain() -> None:
    assert parse_version("1.2.3") == SemVer(1, 2, 3, None, None)


def test_parse_version_prerelease_and_build() -> None:
    v = parse_version("1.0.0-alpha.1+build.5")
    assert (v.prerelease, v.build) == ("alpha.1", "build.5")
    assert str(v) == "1.0.0-alpha.1+build.5"


def test_parse_version_zero_and_large_numbers() -> None:
    v = parse_version("0.0.0")
    assert str(v) == "0.0.0"
    big = 10**30
    assert parse_version(f"{big}.0.1").major == big


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.3-", "1.2.3-01", "1.2.3+", "v1.2.3", " 1.2.3", "1.2.3\n", "1.2.a"],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_version(text)


def test_parse_version_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(["1.2.3"])  # type: ignore[arg-type]


# ---------- parse_commit_title ----------


def test_title_feat_is_minor() -> None:
    c = parse_commit_title("feat(api): add endpoint")
    assert c == ConventionalCommit("feat(api): add endpoint", "feat", "api", "add endpoint", False, "minor")


@pytest.mark.parametrize("kind", ["fix", "perf"])
def test_title_fix_and_perf_are_patch(kind: str) -> None:
    c = parse_commit_title(f"{kind}: something")
    assert c is not None and c.level == "patch" and c.scope is None


def test_title_breaking_marker_is_major() -> None:
    c = parse_commit_title("chore(core)!: drop python 3.10")
    assert c is not None and c.breaking and c.level == "major"


def test_title_type_is_case_insensitive() -> None:
    c = parse_commit_title("FEAT: loud")
    assert c is not None and c.type == "feat" and c.level == "minor"


@pytest.mark.parametrize("title", ["docs: readme", "chore: deps", "refactor(x): y", "ci: pipeline"])
def test_title_non_bumping_types_have_no_level(title: str) -> None:
    c = parse_commit_title(title)
    assert c is not None and c.level is None


def test_title_empty_scope_is_allowed() -> None:
    c = parse_commit_title("fix(): thing")
    assert c is not None and c.scope == ""


@pytest.mark.parametrize(
    "title",
    ["Update readme", "feat add x", "feat:no space", "feat:", "feat(x)", "fix: ", "1feat: x", "feat(a(b)): x"],
)
def test_title_unconventional_returns_none(title: str) -> None:
    assert parse_commit_title(title) is None


@pytest.mark.parametrize("title", ["", "   ", "feat: a\nfix: b", "fix: x\r"])
def test_title_malformed_records_raise(title: str) -> None:
    with pytest.raises(ValueError):
        parse_commit_title(title)


def test_title_non_str_raises_type_error() -> None:
    for bad in (None, 1, b"feat: x", ["feat: x"], ("feat: x",)):
        with pytest.raises(TypeError):
            parse_commit_title(bad)  # type: ignore[arg-type]


# ---------- next_version: core bump rules ----------


def test_patch_bump_from_fix() -> None:
    r = next_version("1.2.3", ["fix: a"])
    assert isinstance(r, BumpResult)
    assert (r.level, r.next_version) == ("patch", "1.2.4")


def test_minor_bump_resets_patch() -> None:
    assert next_version("1.2.3", ["fix: a", "feat: b"]).next_version == "1.3.0"


def test_major_bump_resets_minor_and_patch() -> None:
    assert next_version("1.2.3", ["feat!: b", "feat: c"]).next_version == "2.0.0"


def test_breaking_fix_is_major() -> None:
    assert next_version("1.2.3", ["fix!: b"]).next_version == "2.0.0"


def test_no_releasable_commits_gives_none() -> None:
    r = next_version("1.2.3", ["docs: x", "chore: y"])
    assert r.level is None and r.next_version is None
    assert len(r.considered) == 2


def test_empty_titles_gives_none() -> None:
    r = next_version("0.1.0", [])
    assert r.next_version is None and r.considered == () and r.ignored == ()


def test_tuple_titles_accepted() -> None:
    assert next_version("1.0.0", ("feat: x",)).next_version == "1.1.0"


def test_build_metadata_dropped_from_result() -> None:
    r = next_version("1.0.0+meta", ["fix: x"])
    assert r.current == "1.0.0+meta"
    assert r.next_version == "1.0.1"


def test_zero_major_breaking_is_major() -> None:
    assert next_version("0.4.2", ["feat!: x"]).next_version == "1.0.0"


def test_result_is_frozen() -> None:
    r = next_version("1.0.0", [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.level = "major"  # type: ignore[misc]


# ---------- next_version: ordering and ignored titles ----------


def test_considered_and_ignored_are_sorted() -> None:
    r = next_version("1.0.0", ["fix: z", "not conventional", "feat: a", "bogus"])
    assert [c.title for c in r.considered] == ["feat: a", "fix: z"]
    assert r.ignored == ("bogus", "not conventional")


def test_result_independent_of_input_order() -> None:
    titles = ["fix(a): one", "feat: two", "junk", "docs: three", "fix!: four"]
    forward = next_version("1.1.1", titles)
    backward = next_version("1.1.1", list(reversed(titles)))
    assert forward == backward


def test_duplicate_titles_are_kept() -> None:
    r = next_version("1.0.0", ["fix: x", "fix: x"])
    assert len(r.considered) == 2 and r.next_version == "1.0.1"


def test_unconventional_titles_do_not_change_result() -> None:
    assert next_version("1.0.0", ["whatever"]).next_version is None


# ---------- next_version: prerelease handling ----------


def test_prerelease_patch_releases_base() -> None:
    assert next_version("1.2.3-rc.1", ["fix: x"]).next_version == "1.2.3"


def test_prerelease_minor_from_patch_zero_releases_base() -> None:
    assert next_version("2.1.0-rc.1", ["feat: x"]).next_version == "2.1.0"


def test_prerelease_minor_from_nonzero_patch_bumps_minor() -> None:
    assert next_version("2.1.2-rc.1", ["feat: x"]).next_version == "2.2.0"


def test_prerelease_major_from_x0_0_releases_base() -> None:
    assert next_version("3.0.0-beta", ["feat!: x"]).next_version == "3.0.0"


def test_prerelease_major_from_nonzero_minor_bumps_major() -> None:
    assert next_version("3.1.0-beta", ["feat!: x"]).next_version == "4.0.0"


def test_prerelease_with_no_release_gives_none() -> None:
    assert next_version("1.0.0-rc.1", ["docs: x"]).next_version is None


def test_prerelease_tag_starts_at_one() -> None:
    assert next_version("1.2.3", ["feat: x"], prerelease="rc").next_version == "1.3.0-rc.1"


def test_prerelease_tag_increments_same_base_and_tag() -> None:
    assert next_version("1.3.0-rc.1", ["feat: x"], prerelease="rc").next_version == "1.3.0-rc.2"


def test_prerelease_tag_resets_for_different_tag() -> None:
    assert next_version("1.3.0-beta.4", ["feat: x"], prerelease="rc").next_version == "1.3.0-rc.1"


def test_prerelease_tag_resets_for_new_base() -> None:
    assert next_version("1.2.3-rc.5", ["feat: x"], prerelease="rc").next_version == "1.3.0-rc.1"


def test_prerelease_tag_absorbed_release_increments() -> None:
    assert next_version("2.1.0-rc.1", ["feat: x"], prerelease="rc").next_version == "2.1.0-rc.2"


def test_prerelease_tag_with_no_level_gives_none() -> None:
    assert next_version("1.0.0", ["chore: x"], prerelease="rc").next_version is None


# ---------- next_version: invalid arguments ----------


def test_invalid_current_version_raises() -> None:
    with pytest.raises(ValueError):
        next_version("1.0", [])
    with pytest.raises(TypeError):
        next_version(1, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("titles", ["feat: x", None, {"feat: x"}, iter(["feat: x"])])
def test_titles_must_be_list_or_tuple(titles: object) -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", titles)  # type: ignore[arg-type]


def test_title_element_of_wrong_type_raises() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["feat: x", ["fix: y"]])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        next_version("1.0.0", [None])  # type: ignore[list-item]


def test_empty_title_element_raises() -> None:
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: x", ""])


def test_multiline_title_element_raises() -> None:
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: x\nfeat: y"])


@pytest.mark.parametrize("tag", ["", "1", "rc.1", "-rc", "r c", "rc!"])
def test_invalid_prerelease_tag_raises(tag: str) -> None:
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: x"], prerelease=tag)


def test_prerelease_tag_wrong_type_raises() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: x"], prerelease=False)  # type: ignore[arg-type]


def test_huge_version_numbers_do_not_overflow() -> None:
    big = 10**40
    assert next_version(f"{big}.0.0", ["feat!: x"]).next_version == f"{big + 1}.0.0"
