import dataclasses

import pytest

from repo_ready.d30b_semver_bump_114 import (
    Bump,
    Commit,
    ParsedCommit,
    SemVer,
    analyze_commits,
    next_version,
    parse_commit_title,
    parse_semver,
)

BREAKING = "BREAKING" + " CHANGE: " + "drop legacy endpoint"


# --- parse_commit_title -----------------------------------------------------


def test_feat_is_minor():
    parsed = parse_commit_title("feat: add export")
    assert parsed.type == "feat"
    assert parsed.scope is None
    assert parsed.description == "add export"
    assert parsed.breaking is False
    assert parsed.bump is Bump.MINOR


def test_fix_and_perf_are_patch():
    assert parse_commit_title("fix: null deref").bump is Bump.PATCH
    assert parse_commit_title("perf(cache): reuse buffers").bump is Bump.PATCH


def test_scope_is_captured():
    parsed = parse_commit_title("feat(api): new route")
    assert parsed.scope == "api"
    assert parsed.bump is Bump.MINOR


def test_other_types_do_not_bump():
    for title in ("docs: readme", "chore: bump deps", "refactor(core): split", "ci: cache"):
        parsed = parse_commit_title(title)
        assert parsed.type is not None
        assert parsed.bump is Bump.NONE


def test_bang_marks_breaking_major():
    parsed = parse_commit_title("chore(deps)!: drop python 3.8")
    assert parsed.breaking is True
    assert parsed.bump is Bump.MAJOR


def test_bang_without_scope_is_breaking():
    parsed = parse_commit_title("fix!: change default")
    assert parsed.breaking is True
    assert parsed.bump is Bump.MAJOR


def test_non_conventional_title_has_no_bump():
    parsed = parse_commit_title("Update the readme")
    assert parsed == ParsedCommit("Update the readme", None, None, None, False, Bump.NONE)


def test_uppercase_type_is_not_conventional():
    assert parse_commit_title("Feat: shout").bump is Bump.NONE


def test_title_is_stripped():
    assert parse_commit_title("  feat: padded  ").title == "feat: padded"


def test_missing_space_after_colon_is_not_conventional():
    assert parse_commit_title("feat:nospace").type is None


def test_empty_description_is_not_conventional():
    assert parse_commit_title("feat: ").type is None


def test_title_with_trailing_newline_is_rejected():
    with pytest.raises(ValueError):
        parse_commit_title("feat: x\n")


def test_title_with_embedded_newline_is_rejected():
    with pytest.raises(ValueError):
        parse_commit_title("feat: a\nfix: b")


def test_empty_title_is_rejected():
    with pytest.raises(ValueError):
        parse_commit_title("")


def test_whitespace_only_title_is_rejected():
    with pytest.raises(ValueError):
        parse_commit_title("   ")


def test_title_must_be_str():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]


def test_title_list_is_rejected_with_type_error():
    with pytest.raises(TypeError):
        parse_commit_title(["feat: x"])  # type: ignore[arg-type]


def test_parsed_commit_is_frozen():
    parsed = parse_commit_title("feat: x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.bump = Bump.MAJOR  # type: ignore[misc]


# --- analyze_commits --------------------------------------------------------


def test_analyze_keeps_input_order():
    parsed = analyze_commits(["fix: a", "feat: b", "docs: c"])
    assert [item.bump for item in parsed] == [Bump.PATCH, Bump.MINOR, Bump.NONE]


def test_analyze_empty_input_is_empty_tuple():
    assert analyze_commits([]) == ()


def test_analyze_accepts_generator():
    assert len(analyze_commits(t for t in ["fix: a", "fix: b"])) == 2


def test_breaking_footer_in_body_is_major():
    parsed = analyze_commits([Commit("fix: a", "details\n" + BREAKING)])
    assert parsed[0].breaking is True
    assert parsed[0].bump is Bump.MAJOR


def test_breaking_change_hyphen_footer_is_major():
    parsed = analyze_commits([Commit("docs: a", "BREAKING-CHANGE: gone")])
    assert parsed[0].bump is Bump.MAJOR


def test_breaking_footer_must_start_a_line():
    parsed = analyze_commits([Commit("fix: a", "see BREAKING CHANGE: nope")])
    assert parsed[0].bump is Bump.PATCH


def test_breaking_footer_needs_colon_and_space():
    parsed = analyze_commits([Commit("fix: a", "BREAKING CHANGE:nope")])
    assert parsed[0].bump is Bump.PATCH


def test_breaking_footer_with_crlf_body_is_major():
    parsed = analyze_commits([Commit("fix: a", "x\r\n" + BREAKING + "\r\n")])
    assert parsed[0].bump is Bump.MAJOR


def test_body_must_be_str():
    with pytest.raises(TypeError):
        analyze_commits([Commit("fix: a", ["BREAKING CHANGE: x"])])  # type: ignore[arg-type]


def test_body_none_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits([Commit("fix: a", None)])  # type: ignore[arg-type]


def test_commit_record_wrong_type_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits([42])  # type: ignore[list-item]


def test_commit_record_dict_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits([{"title": "feat: x"}])  # type: ignore[list-item]


def test_commit_record_none_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits([None])  # type: ignore[list-item]


def test_commit_title_empty_in_record_is_rejected():
    with pytest.raises(ValueError):
        analyze_commits([Commit("")])


def test_commit_title_type_checked_in_record():
    with pytest.raises(TypeError):
        analyze_commits([Commit(b"feat: x")])  # type: ignore[arg-type]


def test_commits_argument_must_be_iterable():
    with pytest.raises(TypeError):
        analyze_commits(5)  # type: ignore[arg-type]


def test_commits_argument_str_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits("feat: x")  # type: ignore[arg-type]


def test_commits_argument_bytes_is_rejected():
    with pytest.raises(TypeError):
        analyze_commits(b"feat: x")  # type: ignore[arg-type]


# --- parse_semver / SemVer --------------------------------------------------


def test_parse_plain_version():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build():
    version = parse_semver("1.0.0-rc.1+build.5")
    assert version.prerelease == ("rc", "1")
    assert version.build == ("build", "5")
    assert str(version) == "1.0.0-rc.1+build.5"


def test_parse_zero_version():
    assert parse_semver("0.0.0").core == (0, 0, 0)


def test_parse_rejects_leading_zero():
    with pytest.raises(ValueError):
        parse_semver("01.2.3")


def test_parse_rejects_leading_zero_numeric_prerelease():
    with pytest.raises(ValueError):
        parse_semver("1.0.0-01")


def test_parse_rejects_trailing_newline():
    with pytest.raises(ValueError):
        parse_semver("1.2.3\n")


def test_parse_rejects_v_prefix():
    with pytest.raises(ValueError):
        parse_semver("v1.2.3")


def test_parse_rejects_missing_patch():
    with pytest.raises(ValueError):
        parse_semver("1.2")


def test_parse_rejects_empty_string():
    with pytest.raises(ValueError):
        parse_semver("")


def test_parse_rejects_empty_prerelease_identifier():
    with pytest.raises(ValueError):
        parse_semver("1.0.0-rc..1")


def test_parse_rejects_non_str():
    with pytest.raises(TypeError):
        parse_semver(1)  # type: ignore[arg-type]


def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)  # type: ignore[arg-type]


def test_semver_rejects_negative_component():
    with pytest.raises(ValueError):
        SemVer(0, -1, 0)


def test_semver_rejects_float_component():
    with pytest.raises(TypeError):
        SemVer(1.0, 0, 0)  # type: ignore[arg-type]


def test_semver_rejects_list_prerelease():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]


def test_semver_rejects_invalid_prerelease_identifier():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("bad id",))


def test_semver_rejects_non_str_build_identifier():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=(5,))  # type: ignore[arg-type]


def test_semver_huge_component_is_allowed():
    big = 10**30
    assert str(SemVer(big, 0, 0)) == f"{big}.0.0"


# --- next_version: releases -------------------------------------------------


def test_fix_bumps_patch():
    assert next_version("1.2.3", ["fix: a"]) == "1.2.4"


def test_feat_bumps_minor_and_resets_patch():
    assert next_version("1.2.3", ["feat: a"]) == "1.3.0"


def test_breaking_bumps_major_and_resets():
    assert next_version("1.2.3", ["feat!: a"]) == "2.0.0"


def test_breaking_footer_bumps_major():
    assert next_version("1.2.3", [Commit("fix: a", BREAKING)]) == "2.0.0"


def test_highest_bump_wins_patch_then_minor():
    assert next_version("1.2.3", ["fix: a", "feat: b", "fix: c"]) == "1.3.0"


def test_highest_bump_wins_minor_then_major():
    assert next_version("1.2.3", ["feat: a", "fix!: b"]) == "2.0.0"


def test_order_does_not_change_result():
    forward = next_version("1.2.3", ["fix: a", "feat: b", "chore: c"])
    backward = next_version("1.2.3", ["chore: c", "feat: b", "fix: a"])
    assert forward == backward == "1.3.0"


def test_no_releasable_commits_returns_none():
    assert next_version("1.2.3", ["docs: a", "chore: b", "random text"]) is None


def test_empty_commits_returns_none():
    assert next_version("1.2.3", []) is None


def test_zero_major_breaking_bumps_to_one():
    assert next_version("0.4.2", ["feat!: x"]) == "1.0.0"


def test_zero_major_feat_bumps_minor():
    assert next_version("0.4.2", ["feat: x"]) == "0.5.0"


def test_zero_version_from_fix():
    assert next_version("0.0.0", ["fix: x"]) == "0.0.1"


def test_accepts_semver_object():
    assert next_version(SemVer(1, 0, 0), ["fix: a"]) == "1.0.1"


def test_build_metadata_is_dropped():
    assert next_version("1.0.0+meta", ["fix: a"]) == "1.0.1"


def test_large_numbers_bump_without_overflow():
    big = 10**20
    assert next_version(f"{big}.5.7", ["feat: a"]) == f"{big}.6.0"


def test_accepts_generator_of_commits():
    assert next_version("1.0.0", (t for t in ["fix: a"])) == "1.0.1"


# --- next_version: pre-releases ---------------------------------------------


def test_prerelease_tag_on_stable_bumps_core():
    assert next_version("1.2.3", ["feat: a"], prerelease="rc") == "1.3.0-rc.1"


def test_prerelease_increments_counter_for_same_tag():
    assert next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc") == "1.3.0-rc.2"


def test_prerelease_counter_increments_across_digits():
    assert next_version("1.3.0-rc.9", ["fix: a"], prerelease="rc") == "1.3.0-rc.10"


def test_prerelease_with_different_tag_restarts_counter():
    assert next_version("1.3.0-alpha.4", ["fix: a"], prerelease="rc") == "1.3.0-rc.1"


def test_prerelease_bare_tag_restarts_counter():
    assert next_version("1.3.0-rc", ["fix: a"], prerelease="rc") == "1.3.0-rc.1"


def test_prerelease_with_new_core_restarts_counter():
    assert next_version("1.3.1-rc.4", ["feat: a"], prerelease="rc") == "1.4.0-rc.1"


def test_prerelease_multi_identifier_tag():
    assert next_version("1.0.0", ["fix: a"], prerelease="beta.1") == "1.0.1-beta.1.1"


def test_pending_prerelease_graduates_on_patch():
    assert next_version("1.2.0-rc.1", ["fix: a"]) == "1.2.0"


def test_pending_prerelease_graduates_on_feat_patch_core():
    assert next_version("1.2.0-rc.1", ["feat: a"]) == "1.2.0"


def test_pending_prerelease_graduates_on_minor_core():
    assert next_version("2.0.0-rc.1", ["feat: a"]) == "2.0.0"


def test_pending_major_prerelease_graduates_on_breaking():
    assert next_version("2.0.0-beta.2", ["feat!: a"]) == "2.0.0"


def test_pending_minor_prerelease_bumped_by_breaking_goes_to_next_major():
    assert next_version("2.1.0-rc.1", ["feat!: a"]) == "3.0.0"


def test_pending_prerelease_with_feat_on_patch_core_bumps_minor():
    assert next_version("1.2.1-rc.1", ["feat: a"]) == "1.3.0"


def test_pending_prerelease_patch_core_bumped_by_fix_is_not_graduated():
    assert next_version("1.2.1-rc.1", ["fix: a"]) == "1.2.1"


def test_pending_prerelease_no_releasable_commits_is_none():
    assert next_version("1.2.0-rc.1", ["docs: a"]) is None


def test_graduated_prerelease_has_no_prerelease_suffix():
    assert "-" not in next_version("1.2.0-rc.3+build", ["fix: a"])


def test_prerelease_none_means_final_release():
    assert next_version("1.2.0-rc.1", ["fix: a"], prerelease=None) == "1.2.0"


# --- next_version: invalid input --------------------------------------------


@pytest.mark.parametrize("bad", ["", "1.2", "v1.2.3", "1.2.3.4", "1.2.3\n", "01.0.0"])
def test_malformed_current_version_rejected(bad):
    with pytest.raises(ValueError):
        next_version(bad, ["fix: a"])


def test_current_version_must_be_str_or_semver():
    with pytest.raises(TypeError):
        next_version(123, ["fix: a"])  # type: ignore[arg-type]


def test_current_version_none_is_rejected():
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]


def test_current_version_list_is_rejected():
    with pytest.raises(TypeError):
        next_version(["1.0.0"], ["fix: a"])  # type: ignore[arg-type]


def test_commits_list_element_wrong_type_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a", 7])  # type: ignore[list-item]


def test_commits_none_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", None)  # type: ignore[arg-type]


def test_empty_title_in_commits_rejected():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a", ""])


def test_empty_prerelease_tag_rejected():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease="")


def test_prerelease_tag_with_space_rejected():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease="rc 1")


def test_prerelease_tag_with_leading_zero_rejected():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease="01")


def test_prerelease_tag_with_trailing_newline_rejected():
    with pytest.raises(ValueError):
        next_version("1.0.0", ["fix: a"], prerelease="rc\n")


def test_prerelease_tag_must_be_str():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


def test_prerelease_false_is_rejected_not_treated_as_none():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=False)  # type: ignore[arg-type]


def test_prerelease_empty_list_is_rejected():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=[])  # type: ignore[arg-type]


# --- determinism ------------------------------------------------------------


def test_repeated_calls_are_identical():
    commits = ["feat: a", "fix!: b"]
    results = {next_version("1.0.0", commits, prerelease="rc") for _ in range(5)}
    assert results == {"2.0.0-rc.1"}


def test_input_list_is_not_mutated():
    commits = ["fix: a", "feat: b"]
    next_version("1.0.0", commits)
    assert commits == ["fix: a", "feat: b"]


def test_prerelease_counter_advances_when_pending_core_already_targeted():
    assert next_version("1.3.0-rc.4", ["feat: a"], prerelease="rc") == "1.3.0-rc.5"
