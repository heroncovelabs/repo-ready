"""Tests for :mod:`repo_ready.nginx_upstream_weight_picker`."""

from __future__ import annotations

import pytest

from repo_ready.nginx_upstream_weight_picker import (
    DEFAULT_WEIGHT,
    UpstreamServer,
    WeightPicker,
    parse_server_line,
    parse_upstream_servers,
    select_servers,
    smooth_weighted_sequence,
)

UPSTREAM = """
# application pool
upstream app {
    server 10.0.0.1:8080 weight=5;
    server 10.0.0.2:8080 weight=1;
    server 10.0.0.3:8080 down;
    server 10.0.0.4:8080 backup;
}
"""


def test_parse_server_line_defaults() -> None:
    server = parse_server_line("server 10.0.0.1:8080;")
    assert server == UpstreamServer(address="10.0.0.1:8080")
    assert server.weight == DEFAULT_WEIGHT
    assert server.down is False
    assert server.backup is False
    assert server.eligible is True


def test_parse_server_line_full_parameters() -> None:
    server = parse_server_line(
        "  server 10.0.0.9:9000 weight=7 max_fails=3 fail_timeout=10s backup;"
    )
    assert server.address == "10.0.0.9:9000"
    assert server.weight == 7
    assert server.max_fails == 3
    assert server.fail_timeout == "10s"
    assert server.backup is True
    assert server.down is False


def test_parse_server_line_down_and_disabled() -> None:
    assert parse_server_line("server a:80 down;").down is True
    assert parse_server_line("server a:80 disabled;").down is True
    assert parse_server_line("server a:80 down;").eligible is False


def test_parse_server_line_keeps_unknown_bare_params() -> None:
    server = parse_server_line("server unix:/tmp/app.sock weight=2;")
    assert server.address == "unix:/tmp/app.sock"
    assert server.weight == 2


@pytest.mark.parametrize(
    "line",
    [
        "server;",
        "server   ;",
        "server a:80 weight=0;",
        "server a:80 weight=-3;",
        "server a:80 weight=abc;",
        "server a:80 max_fails=-1;",
        "server a:80 resolve=off;",
        "upstream app {",
        "",
    ],
)
def test_parse_server_line_rejects_invalid(line: str) -> None:
    with pytest.raises(ValueError):
        parse_server_line(line)


def test_parse_server_line_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_server_line(123)  # type: ignore[arg-type]


def test_parse_upstream_servers_ignores_outside_and_comments() -> None:
    servers = parse_upstream_servers(UPSTREAM)
    assert [s.address for s in servers] == [
        "10.0.0.1:8080",
        "10.0.0.2:8080",
        "10.0.0.3:8080",
        "10.0.0.4:8080",
    ]
    assert servers[2].down is True
    assert servers[3].backup is True


def test_parse_upstream_servers_ignores_server_outside_block() -> None:
    text = "server 1.1.1.1:80;\nupstream app {\n server 2.2.2.2:80;\n}\nserver 3.3.3.3:80;\n"
    assert [s.address for s in parse_upstream_servers(text)] == ["2.2.2.2:80"]


def test_parse_upstream_servers_empty_and_unclosed() -> None:
    assert parse_upstream_servers("") == ()
    assert parse_upstream_servers("# nothing here\n") == ()
    unclosed = "upstream app {\n server 1.1.1.1:80 weight=2;\n"
    assert [s.address for s in parse_upstream_servers(unclosed)] == ["1.1.1.1:80"]


def test_parse_upstream_servers_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_upstream_servers(None)  # type: ignore[arg-type]


def test_smooth_sequence_excludes_down_and_backup() -> None:
    servers = parse_upstream_servers(UPSTREAM)
    picks = smooth_weighted_sequence(servers, 6)
    assert picks == (
        "10.0.0.1:8080",
        "10.0.0.1:8080",
        "10.0.0.1:8080",
        "10.0.0.2:8080",
        "10.0.0.1:8080",
        "10.0.0.1:8080",
    )
    assert "10.0.0.3:8080" not in picks
    assert "10.0.0.4:8080" not in picks


def test_smooth_sequence_is_deterministic_and_periodic() -> None:
    servers = (
        UpstreamServer("a", weight=3),
        UpstreamServer("b", weight=2),
        UpstreamServer("c", weight=1),
    )
    first = smooth_weighted_sequence(servers, 12)
    second = smooth_weighted_sequence(servers, 12)
    assert first == second
    assert first[:6] == first[6:]
    assert first.count("a") == 6
    assert first.count("b") == 4
    assert first.count("c") == 2


def test_smooth_sequence_equal_weights_round_robin() -> None:
    servers = (UpstreamServer("a"), UpstreamServer("b"), UpstreamServer("c"))
    assert smooth_weighted_sequence(servers, 6) == ("a", "b", "c", "a", "b", "c")


def test_smooth_sequence_uses_backup_only_when_primaries_down() -> None:
    servers = (
        UpstreamServer("primary", weight=4, down=True),
        UpstreamServer("backup", weight=1, backup=True),
    )
    assert smooth_weighted_sequence(servers, 3) == ("backup", "backup", "backup")


def test_smooth_sequence_zero_count() -> None:
    assert smooth_weighted_sequence((UpstreamServer("a"),), 0) == ()


def test_smooth_sequence_no_eligible_servers() -> None:
    with pytest.raises(ValueError):
        smooth_weighted_sequence((UpstreamServer("a", down=True),), 1)
    with pytest.raises(ValueError):
        smooth_weighted_sequence((), 1)


def test_smooth_sequence_invalid_count() -> None:
    servers = (UpstreamServer("a"),)
    with pytest.raises(ValueError):
        smooth_weighted_sequence(servers, -1)
    with pytest.raises(TypeError):
        smooth_weighted_sequence(servers, 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        smooth_weighted_sequence(servers, True)  # type: ignore[arg-type]


def test_smooth_sequence_rejects_non_server_items() -> None:
    with pytest.raises(TypeError):
        smooth_weighted_sequence(("a",), 1)  # type: ignore[arg-type]


def test_select_servers_matches_smooth_sequence() -> None:
    servers = parse_upstream_servers(UPSTREAM)
    assert select_servers(servers, 5) == smooth_weighted_sequence(servers, 5)


def test_picker_stateful_matches_batch() -> None:
    servers = (
        UpstreamServer("a", weight=5),
        UpstreamServer("b", weight=1),
        UpstreamServer("c", weight=1, down=True),
    )
    picker = WeightPicker(servers)
    assert picker.candidates == (servers[0], servers[1])
    assert picker.period == 6
    assert picker.pick_many(12) == smooth_weighted_sequence(servers, 12)


def test_picker_reset_restarts_sequence() -> None:
    picker = WeightPicker((UpstreamServer("a", weight=2), UpstreamServer("b")))
    first = picker.pick_many(3)
    picker.reset()
    assert picker.pick_many(3) == first


def test_picker_without_candidates_raises() -> None:
    picker = WeightPicker((UpstreamServer("a", down=True),))
    assert picker.period == 0
    with pytest.raises(ValueError):
        picker.pick()
    with pytest.raises(ValueError):
        picker.pick_many(-1)


def test_picker_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        WeightPicker("a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WeightPicker(("a",))  # type: ignore[arg-type]
    picker = WeightPicker((UpstreamServer("a"),))
    with pytest.raises(TypeError):
        picker.pick_many("2")  # type: ignore[arg-type]
