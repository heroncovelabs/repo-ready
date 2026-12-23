import itertools

import pytest

from repo_ready.color_hex_rgb_hsl_converter_s23p1 import (
    contrast_ratio,
    hex_to_hsl,
    hsl_to_hex,
    hsl_to_rgb,
    meets_wcag,
    normalize_hex,
    parse_hex,
    relative_luminance,
    rgb_to_hex,
    rgb_to_hsl,
    validate_rgb,
)


# --- hex parsing -----------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ("#000000", (0, 0, 0)),
        ("#ffffff", (255, 255, 255)),
        ("#FFFFFF", (255, 255, 255)),
        ("#1a2B3c", (26, 43, 60)),
        ("#fff", (255, 255, 255)),
        ("#000", (0, 0, 0)),
        ("#abc", (170, 187, 204)),
        ("#F0a", (255, 0, 170)),
    ],
)
def test_parse_hex_valid(value, expected):
    assert parse_hex(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "#", "fff", "ffffff", "#ff", "#ffff", "#fffff", "#fffffff", "#ggg", "#12345z",
     " #fff", "#fff ", "#fff\n", "##fff", "0xffffff"],
)
def test_parse_hex_rejects_malformed(value):
    with pytest.raises(ValueError):
        parse_hex(value)


@pytest.mark.parametrize("value", [None, 0xFFFFFF, b"#fff", (255, 255, 255)])
def test_parse_hex_rejects_non_str(value):
    with pytest.raises(TypeError):
        parse_hex(value)


def test_normalize_hex():
    assert normalize_hex("#ABC") == "#aabbcc"
    assert normalize_hex("#A1B2C3") == "#a1b2c3"


# --- RGB validation and formatting ----------------------------------------


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ((0, 0, 0), "#000000"),
        ((255, 255, 255), "#ffffff"),
        ((26, 43, 60), "#1a2b3c"),
        ([1, 2, 3], "#010203"),
    ],
)
def test_rgb_to_hex(rgb, expected):
    assert rgb_to_hex(rgb) == expected


def test_validate_rgb_returns_tuple():
    assert validate_rgb([10, 20, 30]) == (10, 20, 30)


@pytest.mark.parametrize("rgb", [(0, 0), (0, 0, 0, 0), (), (-1, 0, 0), (0, 256, 0), (0, 0, 1000)])
def test_rgb_rejects_bad_values(rgb):
    with pytest.raises(ValueError):
        rgb_to_hex(rgb)


@pytest.mark.parametrize(
    "rgb", ["#fff", "abc", None, 255, {0, 1, 2}, (1.0, 2, 3), (True, 0, 0), (0, "1", 2), (0, None, 0)]
)
def test_rgb_rejects_bad_types(rgb):
    with pytest.raises(TypeError):
        rgb_to_hex(rgb)


def test_hex_rgb_round_trip_all_shorthands():
    for digits in itertools.product("0123456789abcdef", repeat=3):
        short = "#" + "".join(digits)
        assert rgb_to_hex(parse_hex(short)) == normalize_hex(short)
        assert parse_hex(rgb_to_hex(parse_hex(short))) == parse_hex(short)


# --- HSL conversion -------------------------------------------------------


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ((0, 0, 0), (0.0, 0.0, 0.0)),
        ((255, 255, 255), (0.0, 0.0, 100.0)),
        ((255, 0, 0), (0.0, 100.0, 50.0)),
        ((0, 255, 0), (120.0, 100.0, 50.0)),
        ((0, 0, 255), (240.0, 100.0, 50.0)),
        ((255, 255, 0), (60.0, 100.0, 50.0)),
        ((0, 255, 255), (180.0, 100.0, 50.0)),
        ((255, 0, 255), (300.0, 100.0, 50.0)),
        ((128, 0, 0), (0.0, 100.0, 128 / 255 * 50)),
        ((255, 0, 1), (360 - 60 / 255, 100.0, 50.0)),
    ],
)
def test_rgb_to_hsl_known_values(rgb, expected):
    assert rgb_to_hsl(rgb) == pytest.approx(expected, abs=1e-12)


def test_rgb_to_hsl_gray_has_zero_hue_and_saturation():
    h, s, l = rgb_to_hsl((128, 128, 128))
    assert (h, s) == (0.0, 0.0)
    assert l == pytest.approx(128 / 255 * 100)


def test_rgb_to_hsl_hue_stays_below_360():
    for rgb in [(255, 0, 1), (200, 10, 11), (1, 0, 0)]:
        h, _, _ = rgb_to_hsl(rgb)
        assert 0 <= h < 360


@pytest.mark.parametrize(
    "hsl, expected",
    [
        ((0, 0, 0), (0, 0, 0)),
        ((0, 0, 100), (255, 255, 255)),
        ((0, 100, 50), (255, 0, 0)),
        ((120, 100, 50), (0, 255, 0)),
        ((240, 100, 50), (0, 0, 255)),
        ((60, 100, 50), (255, 255, 0)),
        ((180, 100, 50), (0, 255, 255)),
        ((300, 100, 50), (255, 0, 255)),
        ((0, 0, 50), (128, 128, 128)),
        ((210, 50, 40), (51, 102, 153)),
        ((30.0, 100.0, 50.0), (255, 128, 0)),
    ],
)
def test_hsl_to_rgb_known_values(hsl, expected):
    assert hsl_to_rgb(hsl) == expected


def test_hsl_to_rgb_wraps_hue():
    assert hsl_to_rgb((360, 100, 50)) == (255, 0, 0)
    assert hsl_to_rgb((480, 100, 50)) == (0, 255, 0)
    assert hsl_to_rgb((-120, 100, 50)) == (0, 0, 255)
    assert hsl_to_rgb([720.0, 100, 50]) == (255, 0, 0)


def test_hsl_to_rgb_rounds_half_up():
    # lightness 50% of 255 is 127.5 which rounds up to 128.
    assert hsl_to_rgb((0, 0, 50)) == (128, 128, 128)


@pytest.mark.parametrize(
    "hsl",
    [(0, -1, 50), (0, 101, 50), (0, 50, -0.1), (0, 50, 100.5), (0, 0), (0, 0, 0, 0),
     (float("nan"), 50, 50), (float("inf"), 50, 50), (0, float("nan"), 50)],
)
def test_hsl_to_rgb_rejects_bad_values(hsl):
    with pytest.raises(ValueError):
        hsl_to_rgb(hsl)


@pytest.mark.parametrize(
    "hsl", ["0,0,0", None, 5, ("0", 0, 0), (0, None, 0), (0, 0, True), (0, 0, 1j)]
)
def test_hsl_to_rgb_rejects_bad_types(hsl):
    with pytest.raises(TypeError):
        hsl_to_rgb(hsl)


def test_rgb_hsl_round_trip_is_lossless():
    levels = range(0, 256, 15)
    for rgb in itertools.product(levels, repeat=3):
        assert hsl_to_rgb(rgb_to_hsl(rgb)) == rgb


def test_hex_hsl_helpers():
    assert hex_to_hsl("#f00") == (0.0, 100.0, 50.0)
    assert hsl_to_hex((210, 50, 40)) == "#336699"
    assert hsl_to_hex(hex_to_hsl("#1A2B3C")) == "#1a2b3c"


def test_conversions_are_deterministic():
    assert [rgb_to_hsl((12, 34, 56)) for _ in range(3)] == [rgb_to_hsl((12, 34, 56))] * 3
    assert [contrast_ratio("#123", "#fed") for _ in range(3)] == [contrast_ratio("#123", "#fed")] * 3


# --- WCAG luminance and contrast -----------------------------------------


def test_relative_luminance_extremes():
    assert relative_luminance("#000") == 0.0
    assert relative_luminance("#fff") == 1.0
    assert relative_luminance((255, 255, 255)) == 1.0


def test_relative_luminance_primaries():
    assert relative_luminance("#f00") == pytest.approx(0.2126, abs=1e-15)
    assert relative_luminance("#0f0") == pytest.approx(0.7152, abs=1e-15)
    assert relative_luminance("#00f") == pytest.approx(0.0722, abs=1e-15)


def test_relative_luminance_linear_segment():
    # 10/255 is below the 0.04045 threshold so the linear branch applies.
    assert relative_luminance((10, 10, 10)) == pytest.approx(10 / 255 / 12.92, rel=1e-15)


def test_contrast_ratio_black_white_is_exactly_21():
    assert contrast_ratio("#000", "#fff") == 21.0
    assert contrast_ratio((255, 255, 255), (0, 0, 0)) == 21.0


def test_contrast_ratio_same_color_is_one():
    assert contrast_ratio("#777", "#777777") == 1.0
    assert contrast_ratio((12, 34, 56), "#0c2238") == 1.0


def test_contrast_ratio_is_symmetric():
    assert contrast_ratio("#336699", "#ffcc00") == contrast_ratio("#ffcc00", "#336699")


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("#777777", "#ffffff", 4.478089453577214),
        ("#767676", "#ffffff", 4.542224959605253),
        ("#ff0000", "#ffffff", 1.05 / (0.2126 + 0.05)),
        ("#0000ff", "#ffffff", 1.05 / (0.0722 + 0.05)),
    ],
)
def test_contrast_ratio_known_values(first, second, expected):
    assert contrast_ratio(first, second) == pytest.approx(expected, rel=1e-12)


def test_contrast_ratio_rejects_invalid_colors():
    with pytest.raises(ValueError):
        contrast_ratio("#ggg", "#fff")
    with pytest.raises(ValueError):
        contrast_ratio("#fff", (0, 0, 300))
    with pytest.raises(TypeError):
        contrast_ratio(None, "#fff")
    with pytest.raises(TypeError):
        relative_luminance(123)


@pytest.mark.parametrize(
    "first, second, level, large, expected",
    [
        ("#767676", "#fff", "AA", False, True),
        ("#777777", "#fff", "AA", False, False),
        ("#777777", "#fff", "AA", True, True),
        ("#777777", "#fff", "AAA", False, False),
        ("#000", "#fff", "AAA", False, True),
        ("#767676", "#fff", "aaa", True, True),
        ("#959595", "#fff", "AA", True, False),
    ],
)
def test_meets_wcag(first, second, level, large, expected):
    assert meets_wcag(first, second, level=level, large_text=large) is expected


def test_meets_wcag_large_text_boundary():
    # #949494 is the lightest gray that still reaches 3:1 against white.
    assert meets_wcag("#949494", "#fff", "AA", large_text=True) is True
    assert contrast_ratio("#949494", "#fff") >= 3.0


def test_meets_wcag_rejects_bad_arguments():
    with pytest.raises(ValueError):
        meets_wcag("#000", "#fff", level="A")
    with pytest.raises(TypeError):
        meets_wcag("#000", "#fff", level=2)
    with pytest.raises(TypeError):
        meets_wcag("#000", "#fff", large_text="yes")
