from collections import Counter

import pytest

from repo_ready.nginx_upstream_weight_picker_n23p1 import (
    UpstreamServer,
    parse_server_line,
    parse_upstream,
    pick_sequence,
)


# --- parse_server_line -------------------------------------------------------


def test_parse_full_nginx_line() -> None:
    assert parse_server_line("server 10.0.0.1:8080 weight=5;") == UpstreamServer("10.0.0.1:8080", 5, False)


def test_parse_defaults_weight_to_one() -> None:
    assert parse_server_line("server backend.local:80;") == UpstreamServer("backend.local:80", 1, False)


def test_parse_bare_address_without_keyword_or_semicolon() -> None:
    assert parse_server_line("  10.0.0.3:8080 weight=2  ") == UpstreamServer("10.0.0.3:8080", 2, False)


def test_parse_down_flag_and_weight_in_any_order() -> None:
    expected = UpstreamServer("a:1", 3, True)
    assert parse_server_line("server a:1 down weight=3;") == expected
    assert parse_server_line("server a:1 weight=3 down;") == expected


def test_parse_strips_trailing_comment_and_space_before_semicolon() -> None:
    assert parse_server_line("server a:1 weight=4 ; # primary") == UpstreamServer("a:1", 4)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "server;",
        "server",
        "# only a comment",
    ],
)
def test_parse_rejects_missing_address(line: str) -> None:
    with pytest.raises(ValueError, match="missing server address"):
        parse_server_line(line)


@pytest.mark.parametrize(
    "line",
    ["server a:1 weight=0;", "server a:1 weight=-2;", "server a:1 weight=abc;", "server a:1 weight=;", "server a:1 weight=²;"],
)
def test_parse_rejects_bad_weight(line: str) -> None:
    with pytest.raises(ValueError, match="weight"):
        parse_server_line(line)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("server a:1 weight=2 weight=3;", "duplicate 'weight'"),
        ("server a:1 down down;", "duplicate 'down'"),
        ("server a:1 max_fails=3;", "unsupported parameter"),
        ("server a:1 backup;", "unsupported parameter"),
        ("server weight=3;", "invalid server address"),
        ("server a;b weight=1", "invalid server address"),
    ],
)
def test_parse_rejects_malformed_parameters(line: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_server_line(line)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_server_line(123)  # type: ignore[arg-type]


# --- parse_upstream ----------------------------------------------------------


def test_parse_upstream_keeps_order_and_skips_blanks_and_comments() -> None:
    text = """
    # primary pool
    server 10.0.0.1:80 weight=5;

    server 10.0.0.2:80 down;
    10.0.0.3:80   # implicit weight 1
    """
    assert parse_upstream(text) == [
        UpstreamServer("10.0.0.1:80", 5, False),
        UpstreamServer("10.0.0.2:80", 1, True),
        UpstreamServer("10.0.0.3:80", 1, False),
    ]


def test_parse_upstream_empty_text_yields_empty_list() -> None:
    assert parse_upstream("") == []
    assert parse_upstream("\n  # nothing here\n\n") == []


def test_parse_upstream_rejects_duplicate_addresses() -> None:
    with pytest.raises(ValueError, match="duplicate server address 'a:1'"):
        parse_upstream("server a:1;\nserver a:1 weight=2;")


def test_parse_upstream_propagates_line_errors() -> None:
    with pytest.raises(ValueError, match="unsupported parameter"):
        parse_upstream("server a:1;\nserver b:1 slow_start=30s;")


def test_parse_upstream_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_upstream(["server a:1;"])  # type: ignore[arg-type]


# --- UpstreamServer validation -----------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"address": ""}, ValueError),
        ({"address": "a b"}, ValueError),
        ({"address": "a:1", "weight": 0}, ValueError),
        ({"address": "a:1", "weight": True}, TypeError),
        ({"address": "a:1", "weight": 1.5}, TypeError),
        ({"address": "a:1", "down": "yes"}, TypeError),
    ],
)
def test_upstream_server_validates_fields(kwargs: dict, error: type) -> None:
    with pytest.raises(error):
        UpstreamServer(**kwargs)


# --- pick_sequence -----------------------------------------------------------


def test_pick_matches_nginx_reference_sequence() -> None:
    servers = [UpstreamServer("a", 5), UpstreamServer("b", 1), UpstreamServer("c", 1)]
    assert pick_sequence(servers, 7) == ["a", "a", "b", "a", "c", "a", "a"]


def test_pick_sequence_repeats_with_period_equal_to_total_weight() -> None:
    servers = [UpstreamServer("a", 5), UpstreamServer("b", 1), UpstreamServer("c", 1)]
    assert pick_sequence(servers, 14) == pick_sequence(servers, 7) * 2


def test_pick_distribution_is_proportional_to_weights() -> None:
    servers = [UpstreamServer("a", 3), UpstreamServer("b", 2), UpstreamServer("c", 1)]
    assert Counter(pick_sequence(servers, 60)) == {"a": 30, "b": 20, "c": 10}


def test_pick_equal_weights_is_plain_round_robin_in_list_order() -> None:
    servers = [UpstreamServer("x"), UpstreamServer("y"), UpstreamServer("z")]
    assert pick_sequence(servers, 6) == ["x", "y", "z", "x", "y", "z"]


def test_pick_excludes_down_servers() -> None:
    servers = [UpstreamServer("a", 5, down=True), UpstreamServer("b", 1), UpstreamServer("c", 2)]
    picks = pick_sequence(servers, 6)
    assert "a" not in picks
    assert picks == ["c", "b", "c", "c", "b", "c"]


def test_pick_single_live_server_always_selected() -> None:
    servers = [UpstreamServer("a", 9, down=True), UpstreamServer("b", 4)]
    assert pick_sequence(servers, 3) == ["b", "b", "b"]


def test_pick_is_deterministic_across_calls() -> None:
    servers = parse_upstream("server a:1 weight=4;\nserver b:1 weight=3;\nserver c:1 weight=2 down;")
    assert pick_sequence(servers, 25) == pick_sequence(servers, 25)


def test_pick_accepts_tuple_input() -> None:
    servers = (UpstreamServer("a", 2), UpstreamServer("b", 1))
    assert pick_sequence(servers, 3) == ["a", "b", "a"]


def test_pick_zero_count_returns_empty_even_without_live_servers() -> None:
    assert pick_sequence([], 0) == []
    assert pick_sequence([UpstreamServer("a", down=True)], 0) == []


def test_pick_end_to_end_from_text() -> None:
    text = "server s1 weight=2;\nserver s2 down;\nserver s3;"
    assert pick_sequence(parse_upstream(text), 6) == ["s1", "s3", "s1", "s1", "s3", "s1"]


@pytest.mark.parametrize(
    "servers",
    [[], [UpstreamServer("a", down=True), UpstreamServer("b", 3, down=True)]],
)
def test_pick_raises_when_no_server_is_up(servers: list) -> None:
    with pytest.raises(ValueError, match="no available servers"):
        pick_sequence(servers, 1)


def test_pick_rejects_negative_count() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        pick_sequence([UpstreamServer("a")], -1)


@pytest.mark.parametrize("count", [1.0, "3", True, None])
def test_pick_rejects_non_integer_count(count: object) -> None:
    with pytest.raises(TypeError, match="count"):
        pick_sequence([UpstreamServer("a")], count)  # type: ignore[arg-type]


def test_pick_rejects_non_server_entries() -> None:
    with pytest.raises(TypeError, match="UpstreamServer"):
        pick_sequence([("a", 1)], 1)  # type: ignore[list-item]
