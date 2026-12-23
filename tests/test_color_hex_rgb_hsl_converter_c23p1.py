import math

import pytest

from repo_ready.color_hex_rgb_hsl_converter_c23p1 import (
    contrast_ratio,
    hex_to_hsl,
    hex_to_rgb,
    hsl_to_hex,
    hsl_to_rgb,
    relative_luminance,
    rgb_to_hex,
    rgb_to_hsl,
)


# --- hex <-> rgb -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("#000000", (0, 0, 0)),
        ("#ffffff", (255, 255, 255)),
        ("#FFFFFF", (255, 255, 255)),
        ("#1a2B3c", (26, 43, 60)),
        ("#fff", (255, 255, 255)),
        ("#000", (0, 0, 0)),
        ("#f0A", (255, 0, 170)),
        ("#123", (17, 34, 51)),
    ],
)
def test_hex_to_rgb(value, expected):
    assert hex_to_rgb(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "#", "fff", "ffffff", "#ff", "#ffff", "#fffff", "#fffffff", "#ggg",
     "#12345z", " #fff", "#fff ", "#fff\n", "##fff", "#１２３"],
)
def test_hex_to_rgb_rejects_malformed(value):
    with pytest.raises(ValueError):
        hex_to_rgb(value)


@pytest.mark.parametrize("value", [None, 0xFFFFFF, b"#fff", (255, 255, 255)])
def test_hex_to_rgb_rejects_non_string(value):
    with pytest.raises(TypeError):
        hex_to_rgb(value)


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((0, 0, 0), "#000000"),
        ((255, 255, 255), "#ffffff"),
        ((26, 43, 60), "#1a2b3c"),
        ([1, 2, 3], "#010203"),
    ],
)
def test_rgb_to_hex(rgb, expected):
    assert rgb_to_hex(rgb) == expected


def test_hex_rgb_round_trip_all_short_forms():
    for r in range(16):
        for g in range(16):
            for b in range(16):
                short = f"#{r:x}{g:x}{b:x}"
                assert rgb_to_hex(hex_to_rgb(short)) == f"#{r:x}{r:x}{g:x}{g:x}{b:x}{b:x}"


@pytest.mark.parametrize(
    "rgb", [(256, 0, 0), (0, -1, 0), (0, 0, 1000), (0, 0), (0, 0, 0, 0), ()]
)
def test_rgb_rejects_bad_values(rgb):
    with pytest.raises(ValueError):
        rgb_to_hex(rgb)


@pytest.mark.parametrize(
    "rgb",
    [(1.0, 0, 0), (True, 0, 0), (0, "1", 0), (0, 0, None), "abc", b"abc", {1, 2, 3}, None],
)
def test_rgb_rejects_bad_types(rgb):
    with pytest.raises(TypeError):
        rgb_to_hex(rgb)


# --- rgb <-> hsl -----------------------------------------------------------


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((0, 0, 0), (0.0, 0.0, 0.0)),
        ((255, 255, 255), (0.0, 0.0, 1.0)),
        ((128, 128, 128), (0.0, 0.0, 128 / 255)),
        ((255, 0, 0), (0.0, 1.0, 0.5)),
        ((0, 255, 0), (120.0, 1.0, 0.5)),
        ((0, 0, 255), (240.0, 1.0, 0.5)),
        ((255, 255, 0), (60.0, 1.0, 0.5)),
        ((0, 255, 255), (180.0, 1.0, 0.5)),
        ((255, 0, 255), (300.0, 1.0, 0.5)),
        ((255, 0, 128), (329.88235294117646, 1.0, 0.5)),
    ],
)
def test_rgb_to_hsl(rgb, expected):
    assert rgb_to_hsl(rgb) == expected


def test_rgb_to_hsl_returns_floats():
    result = rgb_to_hsl((10, 200, 30))
    assert all(type(component) is float for component in result)
    hue, saturation, lightness = result
    assert 0 <= hue < 360
    assert 0 <= saturation <= 1
    assert 0 <= lightness <= 1


@pytest.mark.parametrize(
    ("hsl", "expected"),
    [
        ((0, 0, 0), (0, 0, 0)),
        ((0, 0, 1), (255, 255, 255)),
        ((123, 0, 0.5), (128, 128, 128)),
        ((0, 1, 0.5), (255, 0, 0)),
        ((60, 1, 0.5), (255, 255, 0)),
        ((120, 1, 0.5), (0, 255, 0)),
        ((180, 1, 0.5), (0, 255, 255)),
        ((240, 1, 0.5), (0, 0, 255)),
        ((300, 1, 0.5), (255, 0, 255)),
        ((210, 0.5, 0.25), (32, 64, 96)),
    ],
)
def test_hsl_to_rgb(hsl, expected):
    assert hsl_to_rgb(*hsl) == expected


@pytest.mark.parametrize(
    ("hue", "equivalent"), [(360, 0), (720, 0), (-120, 240), (480.0, 120), (-0.0, 0)]
)
def test_hsl_to_rgb_normalizes_hue(hue, equivalent):
    assert hsl_to_rgb(hue, 1, 0.5) == hsl_to_rgb(equivalent, 1, 0.5)


def test_hsl_to_rgb_rounds_half_up():
    # lightness 0.5 of grey is exactly 127.5 before rounding.
    assert hsl_to_rgb(0, 0, 0.5) == (128, 128, 128)


def test_rgb_hsl_round_trip_is_lossless():
    for r in range(0, 256, 15):
        for g in range(0, 256, 17):
            for b in range(0, 256, 51):
                assert hsl_to_rgb(*rgb_to_hsl((r, g, b))) == (r, g, b)


@pytest.mark.parametrize(
    "hsl", [(0, -0.01, 0.5), (0, 1.01, 0.5), (0, 0.5, -0.1), (0, 0.5, 1.5),
            (math.nan, 0.5, 0.5), (math.inf, 0.5, 0.5), (0, math.nan, 0.5),
            (0, 0.5, -math.inf)],
)
def test_hsl_rejects_bad_values(hsl):
    with pytest.raises(ValueError):
        hsl_to_rgb(*hsl)


@pytest.mark.parametrize(
    "hsl", [("0", 0.5, 0.5), (0, None, 0.5), (0, 0.5, True), (False, 0.5, 0.5)]
)
def test_hsl_rejects_bad_types(hsl):
    with pytest.raises(TypeError):
        hsl_to_rgb(*hsl)


def test_hex_hsl_shortcuts():
    assert hex_to_hsl("#0f0") == (120.0, 1.0, 0.5)
    assert hsl_to_hex(240, 1, 0.5) == "#0000ff"
    assert hsl_to_hex(*hex_to_hsl("#1A2B3C")) == "#1a2b3c"


# --- WCAG luminance and contrast ------------------------------------------


@pytest.mark.parametrize(
    ("color", "expected"),
    [
        ("#000", 0.0),
        ("#fff", 1.0),
        ((255, 0, 0), 0.2126),
        ((0, 255, 0), 0.7152),
        ((0, 0, 255), 0.0722),
        ((10, 10, 10), 10 / 255 / 12.92),
    ],
)
def test_relative_luminance(color, expected):
    assert relative_luminance(color) == pytest.approx(expected, abs=1e-12)


def test_relative_luminance_uses_gamma_above_threshold():
    expected = ((128 / 255 + 0.055) / 1.055) ** 2.4
    assert relative_luminance((128, 128, 128)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("#000", "#fff", 21.0),
        ("#fff", "#000000", 21.0),
        ("#777777", "#ffffff", 4.478089453577214),
        ("#767676", (255, 255, 255), 4.542224959605253),
        ((255, 0, 0), "#fff", 3.9984767707539985),
        ("#abc", "#abc", 1.0),
    ],
)
def test_contrast_ratio(first, second, expected):
    assert contrast_ratio(first, second) == pytest.approx(expected, rel=1e-12)


def test_contrast_ratio_is_symmetric_and_bounded():
    pairs = [("#123456", "#fedcba"), ((0, 0, 0), (1, 1, 1)), ("#f00", "#0f0")]
    for first, second in pairs:
        ratio = contrast_ratio(first, second)
        assert ratio == contrast_ratio(second, first)
        assert 1.0 <= ratio <= 21.0 + 1e-12


def test_contrast_ratio_wcag_thresholds():
    assert contrast_ratio("#767676", "#fff") >= 4.5
    assert contrast_ratio("#777777", "#fff") < 4.5


@pytest.mark.parametrize(
    ("first", "second", "error"),
    [
        ("#ffff", "#000", ValueError),
        ("#000", (0, 0, 256), ValueError),
        (None, "#000", TypeError),
        ("#000", 0, TypeError),
    ],
)
def test_contrast_ratio_rejects_invalid_colors(first, second, error):
    with pytest.raises(error):
        contrast_ratio(first, second)
