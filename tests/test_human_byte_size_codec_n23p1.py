"""Tests for the exact human-readable byte size codec."""

from __future__ import annotations

import pytest

from repo_ready.human_byte_size_codec_n23p1 import format_byte_size, parse_byte_size


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0 B", 0),
        ("7B", 7),
        ("1 KB", 1_000),
        ("1 MB", 1_000_000),
        ("1 GB", 1_000_000_000),
        ("1 KiB", 1_024),
        ("1 MiB", 1_048_576),
        ("1 GiB", 1_073_741_824),
        ("1.5 KiB", 1_536),
        ("0.001 KB", 1),
        ("1.000 B", 1),
        ("007 KB", 7_000),
        (" \t2 MiB\n", 2_097_152),
        ("5000 GB", 5_000_000_000_000),
        ("9007199254740993 B", 9_007_199_254_740_993),
        ("1.0009765625 KiB", 1_025),
    ],
)
def test_parse_valid(text: str, expected: int) -> None:
    assert parse_byte_size(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "   ", "1", "KiB", "-1 B", "+1 B", "1. KB", ".5 KB", "1,5 KB",
     "1e3 B", "1_000 B", "1 K B", "1 KB extra", "\u0661 B", "1\u00a0KB"],
)
def test_parse_malformed(text: str) -> None:
    with pytest.raises(ValueError, match="invalid byte size"):
        parse_byte_size(text)


@pytest.mark.parametrize("text", ["1 kb", "1 Kb", "1 kB", "1 kib", "1 TB", "1 TiB", "1 b"])
def test_parse_unknown_unit(text: str) -> None:
    with pytest.raises(ValueError, match="unknown byte unit"):
        parse_byte_size(text)


@pytest.mark.parametrize("text", ["0.5 B", "1.0001 KB", "0.1 KiB"])
def test_parse_fractional_bytes(text: str) -> None:
    with pytest.raises(ValueError, match="whole number of bytes"):
        parse_byte_size(text)


@pytest.mark.parametrize("value", [None, 1, b"1 KB"])
def test_parse_wrong_type(value: object) -> None:
    with pytest.raises(TypeError):
        parse_byte_size(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("size", "system", "expected"),
    [
        (0, "binary", "0 B"),
        (1_023, "binary", "1023 B"),
        (1_024, "binary", "1 KiB"),
        (1_025, "binary", "1.0009765625 KiB"),
        (1_536, "binary", "1.5 KiB"),
        (1_048_576, "binary", "1 MiB"),
        (1_073_741_823, "binary", "1023.99999904632568359375 MiB"),
        (1_073_741_824, "binary", "1 GiB"),
        (1_099_511_627_776, "binary", "1024 GiB"),
        (999, "decimal", "999 B"),
        (1_000, "decimal", "1 KB"),
        (1_001, "decimal", "1.001 KB"),
        (999_999, "decimal", "999.999 KB"),
        (1_000_000, "decimal", "1 MB"),
        (1_500_000_000, "decimal", "1.5 GB"),
        (2_000_000_000_000, "decimal", "2000 GB"),
    ],
)
def test_format(size: int, system: str, expected: str) -> None:
    assert format_byte_size(size, system=system) == expected


def test_format_defaults_to_binary() -> None:
    assert format_byte_size(2_048) == "2 KiB"


@pytest.mark.parametrize("system", ["binary", "decimal"])
@pytest.mark.parametrize(
    "size", [0, 1, 999, 1_000, 1_024, 123_456_789, 1_073_741_825, 10**30 + 1]
)
def test_round_trip_is_exact(size: int, system: str) -> None:
    assert parse_byte_size(format_byte_size(size, system=system)) == size


def test_format_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        format_byte_size(-1)


@pytest.mark.parametrize("size", [True, 1.0, "1", None])
def test_format_wrong_type(size: object) -> None:
    with pytest.raises(TypeError):
        format_byte_size(size)  # type: ignore[arg-type]


@pytest.mark.parametrize("system", ["", "Binary", "si"])
def test_format_unknown_system(system: str) -> None:
    with pytest.raises(ValueError, match="system must be"):
        format_byte_size(1, system=system)
