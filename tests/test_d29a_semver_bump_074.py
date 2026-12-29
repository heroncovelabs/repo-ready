import dataclasses

import pytest

from repo_ready.d29a_semver_bump_074 import (
    BumpLevel,
    BumpResult,
    ParsedCommit,
    SemVer,
    bump_level_for_titles,
    format_version,
    parse_commit_title,
    parse_version,
    semver_bump,
)


# --- parse_version -----------------------------------------------------------

def test_parse_version_plain():
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_version_prerelease_and_build():
    v = parse_version("1.0.0-rc.1.x-y+build.5")
    assert v == SemVer(1, 0, 0, ("rc", "1", "x-y"), ("build", "5"))


def test_parse_version_zero_is_valid():
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_version_leading_zero_rejected():
    with pytest.raises(ValueError):
        parse_version("01.2.3")


def test_parse_version_numeric_prerelease_leading_zero_rejected():
    with pytest.raises(ValueError):
        parse_version("1.0.0-01")


def test_parse_version_rejects_v_prefix():
    with pytest.raises(ValueError):
        parse_version("v1.2.3")


def test_parse_version_rejects_partial():
    with pytest.raises(ValueError):
        parse_version("1.2")


def test_parse_version_rejects_trailing_text():
    with pytest.raises(ValueError):
        parse_version("1.2.3 ")


def test_parse_version_rejects_empty_prerelease_identifier():
    with pytest.raises(ValueError):
        parse_version("1.2.3-rc..1")


def test_parse_version_rejects_non_str():
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]


def test_parse_version_rejects_none():
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]


def test_parse_version_rejects_str_subclass_bytes():
    with pytest.raises(TypeError):
        parse_version(b"1.2.3")  # type: ignore[arg-type]


def test_parse_version_large_numbers_are_exact():
    big = 10**30
    assert parse_version(f"{big}.0.0") == SemVer(big, 0, 0)


# --- format_version ----------------------------------------------------------

def test_format_version_roundtrip():
    text = "2.0.1-alpha.2+sha.9"
    assert format_version(parse_version(text)) == text


def test_format_version_rejects_non_semver():
    with pytest.raises(TypeError):
        format_version("1.2.3")  # type: ignore[arg-type]


def test_semver_rejects_negative_component():
    with pytest.raises(ValueError):
        SemVer(-1, 0, 0)


def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]


def test_semver_rejects_non_str_prerelease_item():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]


def test_semver_rejects_list_prerelease():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]


# --- parse_commit_title ------------------------------------------------------

def test_parse_commit_feat():
    assert parse_commit_title("feat: add login") == ParsedCommit(
        type="feat", scope=None, description="add login", breaking=False
    )


def test_parse_commit_scope_and_type_lowercased():
    c = parse_commit_title("FIX(api): handle nulls")
    assert c.type == "fix"
    assert c.scope == "api"


def test_parse_commit_empty_scope_is_kept_as_empty_string():
    assert parse_commit_title("fix(): x").scope == ""


def test_parse_commit_breaking_bang_with_scope():
    c = parse_commit_title("refactor(core)!: drop v1 api")
    assert c.breaking is True
    assert c.level is BumpLevel.MAJOR


def test_parse_commit_breaking_bang_without_scope():
    assert parse_commit_title("docs!: rewrite").breaking is True


def test_parse_commit_rejects_missing_space_after_colon():
    with pytest.raises(ValueError):
        parse_commit_title("feat:add login")


def test_parse_commit_rejects_empty_description():
    with pytest.raises(ValueError):
        parse_commit_title("feat: ")


def test_parse_commit_rejects_whitespace_only_description():
    with pytest.raises(ValueError):
        parse_commit_title("feat:  ")


def test_parse_commit_rejects_newline_in_title():
    with pytest.raises(ValueError):
        parse_commit_title("feat: one\ntwo")


def test_parse_commit_rejects_plain_sentence():
    with pytest.raises(ValueError):
        parse_commit_title("Update README")


def test_parse_commit_rejects_empty_string():
    with pytest.raises(ValueError):
        parse_commit_title("")


def test_parse_commit_rejects_non_str():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]


def test_parse_commit_rejects_bytes():
    with pytest.raises(TypeError):
        parse_commit_title(b"feat: x")  # type: ignore[arg-type]


# --- levels ------------------------------------------------------------------

@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("feat: x", BumpLevel.MINOR),
        ("fix: x", BumpLevel.PATCH),
        ("perf: x", BumpLevel.PATCH),
        ("docs: x", BumpLevel.NONE),
        ("chore: x", BumpLevel.NONE),
        ("feat!: x", BumpLevel.MAJOR),
        ("chore!: x", BumpLevel.MAJOR),
    ],
)
def test_commit_level_per_type(title, level):
    assert parse_commit_title(title).level is level


def test_bump_levels_are_ordered():
    assert BumpLevel.NONE < BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


def test_bump_level_for_titles_takes_largest():
    assert bump_level_for_titles(["fix: a", "feat: b", "docs: c"]) is BumpLevel.MINOR


def test_bump_level_for_titles_empty():
    assert bump_level_for_titles([]) is BumpLevel.NONE


def test_bump_level_for_titles_rejects_string():
    with pytest.raises(TypeError):
        bump_level_for_titles("feat: x")


def test_bump_level_for_titles_rejects_nested_list():
    with pytest.raises(TypeError):
        bump_level_for_titles(["feat: x", ["fix: y"]])


# --- semver_bump: release bumps ---------------------------------------------

def test_fix_bumps_patch():
    r = semver_bump("1.2.3", ["fix: x"])
    assert r.version == "1.2.4"
    assert r.level is BumpLevel.PATCH


def test_feat_bumps_minor_and_resets_patch():
    assert semver_bump("1.2.3", ["feat: x"]).version == "1.3.0"


def test_breaking_bumps_major_and_resets_lower():
    assert semver_bump("1.2.3", ["feat!: x"]).version == "2.0.0"


def test_largest_bump_wins_regardless_of_order():
    a = semver_bump("1.2.3", ["feat: a", "fix!: b", "fix: c"])
    b = semver_bump("1.2.3", ["fix: c", "fix!: b", "feat: a"])
    assert a.version == b.version == "2.0.0"


def test_only_non_bumping_types_keep_version():
    r = semver_bump("1.2.3", ["docs: a", "chore: b"])
    assert r.version == "1.2.3"
    assert r.level is BumpLevel.NONE


def test_empty_titles_keep_version():
    r = semver_bump("4.5.6", [])
    assert r.version == "4.5.6"
    assert r.applied == ()
    assert r.ignored == ()


def test_zero_major_breaking_goes_to_one():
    assert semver_bump("0.4.2", ["feat!: x"]).version == "1.0.0"


def test_bump_across_nines_boundary():
    assert semver_bump("1.9.9", ["fix: x"]).version == "1.9.10"


def test_bump_huge_version():
    big = 10**20
    assert semver_bump(f"{big}.0.0", ["fix: x"]).version == f"{big}.0.1"


def test_build_metadata_dropped_on_bump():
    assert semver_bump("1.2.3+meta", ["fix: x"]).version == "1.2.4"


def test_build_metadata_dropped_without_bump():
    assert semver_bump("1.2.3+meta", ["docs: x"]).version == "1.2.3"


def test_no_bump_keeps_prerelease():
    assert semver_bump("1.2.3-rc.1", ["docs: x"]).version == "1.2.3-rc.1"


# --- semver_bump: pre-release handling --------------------------------------

def test_patch_on_prerelease_releases_base():
    assert semver_bump("1.2.3-rc.1", ["fix: x"]).version == "1.2.3"


def test_minor_on_patch_prerelease_bumps_minor():
    assert semver_bump("1.2.3-rc.1", ["feat: x"]).version == "1.3.0"


def test_minor_on_minor_prerelease_releases_base():
    assert semver_bump("1.3.0-beta.2", ["feat: x"]).version == "1.3.0"


def test_major_on_major_prerelease_releases_base():
    assert semver_bump("2.0.0-rc.1", ["feat!: x"]).version == "2.0.0"


def test_major_on_minor_prerelease_bumps_major():
    assert semver_bump("2.1.0-rc.1", ["fix!: x"]).version == "3.0.0"


def test_prerelease_id_on_release_bumps_then_tags():
    r = semver_bump("1.2.3", ["feat: x"], prerelease_id="rc")
    assert r.version == "1.3.0-rc.1"


def test_prerelease_id_increments_existing_counter():
    r = semver_bump("1.3.0-rc.1", ["feat: x"], prerelease_id="rc")
    assert r.version == "1.3.0-rc.2"


def test_prerelease_id_with_different_id_restarts_counter():
    r = semver_bump("1.3.0-beta.4", ["feat: x"], prerelease_id="rc")
    assert r.version == "1.3.0-rc.1"


def test_prerelease_counter_increments_when_base_is_covered():
    r = semver_bump("1.3.0-rc.4", ["fix: x"], prerelease_id="rc")
    assert r.version == "1.3.0-rc.5"


def test_prerelease_id_with_new_base_restarts_counter():
    r = semver_bump("1.3.1-rc.4", ["feat: x"], prerelease_id="rc")
    assert r.version == "1.4.0-rc.1"


def test_prerelease_id_without_bump_keeps_version():
    assert semver_bump("1.3.0", ["docs: x"], prerelease_id="rc").version == "1.3.0"


def test_prerelease_counter_with_non_numeric_tail_restarts():
    r = semver_bump("1.3.0-rc.x", ["feat: x"], prerelease_id="rc")
    assert r.version == "1.3.0-rc.1"


# --- semver_bump: result shape and ordering ---------------------------------

def test_result_is_frozen_dataclass():
    r = semver_bump("1.0.0", ["fix: x"])
    assert isinstance(r, BumpResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.version = "9.9.9"  # type: ignore[misc]


def test_result_records_previous_and_level():
    r = semver_bump("1.0.0", ["feat: x"])
    assert r.previous == "1.0.0"
    assert r.level is BumpLevel.MINOR


def test_applied_preserves_input_order():
    r = semver_bump("1.0.0", ["fix: a", "feat: b", "docs: c"])
    assert [c.description for c in r.applied] == ["a", "b", "c"]


def test_ignored_titles_are_kept_in_order_and_do_not_bump():
    r = semver_bump("1.0.0", ["whatever", "fix: a", "", "Merge branch"])
    assert r.ignored == ("whatever", "", "Merge branch")
    assert r.version == "1.0.1"


def test_accepts_tuple_and_generator():
    assert semver_bump("1.0.0", ("fix: a",)).version == "1.0.1"
    assert semver_bump("1.0.0", (t for t in ["feat: a"])).version == "1.1.0"


def test_result_is_deterministic():
    titles = ["fix: a", "junk", "feat!: b"]
    assert semver_bump("3.1.4", titles) == semver_bump("3.1.4", list(titles))


# --- semver_bump: invalid input ---------------------------------------------

def test_current_must_be_str():
    with pytest.raises(TypeError):
        semver_bump(1, ["fix: x"])  # type: ignore[arg-type]


def test_current_must_be_valid_semver():
    with pytest.raises(ValueError):
        semver_bump("1.2", ["fix: x"])


def test_current_rejects_v_prefix():
    with pytest.raises(ValueError):
        semver_bump("v1.2.3", ["fix: x"])


def test_titles_none_rejected():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", None)  # type: ignore[arg-type]


def test_titles_string_rejected_not_iterated_by_char():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", "fix: x")  # type: ignore[arg-type]


def test_titles_bytes_rejected():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", b"fix: x")  # type: ignore[arg-type]


def test_titles_non_iterable_rejected():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", 5)  # type: ignore[arg-type]


def test_title_item_must_be_str():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", ["fix: x", None])  # type: ignore[list-item]


def test_title_item_nested_list_rejected():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", [["fix: x"]])  # type: ignore[list-item]


def test_bad_title_item_rejected_even_when_others_valid():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", ["feat: ok", 42])  # type: ignore[list-item]


def test_prerelease_id_must_be_str():
    with pytest.raises(TypeError):
        semver_bump("1.0.0", ["fix: x"], prerelease_id=1)  # type: ignore[arg-type]


def test_prerelease_id_empty_rejected():
    with pytest.raises(ValueError):
        semver_bump("1.0.0", ["fix: x"], prerelease_id="")


def test_prerelease_id_with_dot_rejected():
    with pytest.raises(ValueError):
        semver_bump("1.0.0", ["fix: x"], prerelease_id="r.c")


def test_prerelease_id_numeric_rejected():
    with pytest.raises(ValueError):
        semver_bump("1.0.0", ["fix: x"], prerelease_id="1")


def test_prerelease_id_none_means_release():
    assert semver_bump("1.0.0", ["fix: x"], prerelease_id=None).version == "1.0.1"
