import unittest
import xml.etree.ElementTree as ET

from repo_ready.campaign_status_badge_svg import (
    DEFAULT_COLOR,
    GRADE_COLORS,
    MAX_TEXT_LENGTH,
    merged_without_repair_badge,
    percent_color,
    render_status_badge_svg,
    repo_ready_grade_badge,
    verified_tasks_badge,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def _texts(svg: str) -> list:
    root = ET.fromstring(svg)
    return [node.text for node in root.iter(f"{SVG_NS}text")]


def _value_fill(svg: str) -> str:
    root = ET.fromstring(svg)
    return root.findall(f"{SVG_NS}rect")[1].get("fill")


class TestRenderStatusBadgeSvg(unittest.TestCase):
    def test_happy_path_structure(self) -> None:
        svg = render_status_badge_svg("repo-ready", "A")
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, f"{SVG_NS}svg")
        self.assertEqual(root.get("height"), "20")
        self.assertEqual(root.get("role"), "img")
        self.assertEqual(root.get("aria-label"), "repo-ready: A")
        self.assertEqual(root.get("shape-rendering"), "crispEdges")
        self.assertEqual(root.find(f"{SVG_NS}title").text, "repo-ready: A")
        self.assertEqual(_texts(svg), ["repo-ready", "A"])
        self.assertEqual(_value_fill(svg), DEFAULT_COLOR)
        self.assertTrue(svg.endswith("</svg>\n"))

    def test_exact_output_is_stable(self) -> None:
        expected = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="41" height="20" '
            'role="img" aria-label="ab: c" shape-rendering="crispEdges">'
            "<title>ab: c</title>"
            '<rect width="24" height="20" fill="#555"/>'
            '<rect x="24" width="17" height="20" fill="#2ea44f"/>'
            '<g fill="#fff" text-anchor="middle" '
            'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11" '
            'text-rendering="geometricPrecision">'
            '<text x="12" y="14">ab</text>'
            '<text x="32.5" y="14">c</text>'
            "</g></svg>\n"
        )
        self.assertEqual(render_status_badge_svg("ab", "c"), expected)

    def test_deterministic(self) -> None:
        first = render_status_badge_svg("merged without repair", "87.5%")
        second = render_status_badge_svg("merged without repair", "87.5%")
        self.assertEqual(first, second)

    def test_width_grows_with_text(self) -> None:
        short = ET.fromstring(render_status_badge_svg("a", "b"))
        long = ET.fromstring(render_status_badge_svg("a" * 10, "b" * 10))
        self.assertLess(int(short.get("width")), int(long.get("width")))

    def test_custom_color(self) -> None:
        for color, expected in (("#abc", "#abc"), ("#E05D44", "#e05d44")):
            with self.subTest(color=color):
                svg = render_status_badge_svg("x", "y", color=color)
                self.assertEqual(_value_fill(svg), expected)

    def test_escapes_markup(self) -> None:
        svg = render_status_badge_svg("<script>&\"'", "</svg><b>")
        self.assertNotIn("<script>", svg)
        self.assertNotIn("<b>", svg)
        self.assertIn("&lt;script&gt;&amp;&quot;&apos;", svg)
        self.assertEqual(_texts(svg), ["<script>&\"'", "</svg><b>"])

    def test_unicode_text_round_trips(self) -> None:
        svg = render_status_badge_svg("café ✓", "100%")
        self.assertEqual(_texts(svg), ["café ✓", "100%"])

    def test_no_external_resources_or_scripts(self) -> None:
        svg = render_status_badge_svg("label", "value")
        for needle in ("<script", "@import", "@font-face", "href", "url(", "<style"):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, svg)

    def test_rejects_invalid_text(self) -> None:
        for bad in ("", "   ", None, 5, "x" * (MAX_TEXT_LENGTH + 1), "bad\x00char"):
            with self.subTest(label=bad):
                with self.assertRaises(ValueError):
                    render_status_badge_svg(bad, "ok")
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    render_status_badge_svg("ok", bad)

    def test_accepts_max_length_text(self) -> None:
        text = "x" * MAX_TEXT_LENGTH
        self.assertEqual(_texts(render_status_badge_svg(text, text)), [text, text])

    def test_rejects_invalid_color(self) -> None:
        for bad in ("red", "#12", "#1234567", '#fff" onload="x', "", None, "2ea44f"):
            with self.subTest(color=bad):
                with self.assertRaises(ValueError):
                    render_status_badge_svg("x", "y", color=bad)

    def test_color_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            render_status_badge_svg("x", "y", "#fff")  # type: ignore[misc]


class TestPercentColor(unittest.TestCase):
    def test_thresholds(self) -> None:
        expected = {
            100: DEFAULT_COLOR,
            80: DEFAULT_COLOR,
            79.9: "#dfb317",
            50: "#dfb317",
            49.9: "#e05d44",
            0: "#e05d44",
        }
        for percent, color in expected.items():
            with self.subTest(percent=percent):
                self.assertEqual(percent_color(percent), color)

    def test_rejects_out_of_range(self) -> None:
        for bad in (-0.1, 100.1, float("nan"), True, "50", None):
            with self.subTest(percent=bad):
                with self.assertRaises(ValueError):
                    percent_color(bad)


class TestCampaignBadges(unittest.TestCase):
    def test_merged_without_repair(self) -> None:
        svg = merged_without_repair_badge(87.5)
        self.assertEqual(_texts(svg), ["merged without repair", "87.5%"])
        self.assertEqual(_value_fill(svg), DEFAULT_COLOR)

    def test_merged_without_repair_formatting(self) -> None:
        cases = {100: "100%", 0: "0%", 66.666: "66.7%", 42.0: "42%"}
        for percent, text in cases.items():
            with self.subTest(percent=percent):
                self.assertEqual(_texts(merged_without_repair_badge(percent))[1], text)

    def test_merged_without_repair_custom_label_and_errors(self) -> None:
        svg = merged_without_repair_badge(40, label="clean merges")
        self.assertEqual(_texts(svg), ["clean merges", "40%"])
        self.assertEqual(_value_fill(svg), "#e05d44")
        with self.assertRaises(ValueError):
            merged_without_repair_badge(101)

    def test_verified_tasks(self) -> None:
        svg = verified_tasks_badge(12, 15)
        self.assertEqual(_texts(svg), ["verified tasks", "12/15"])
        self.assertEqual(_value_fill(svg), DEFAULT_COLOR)
        self.assertEqual(_value_fill(verified_tasks_badge(1, 3)), "#e05d44")

    def test_verified_tasks_zero_total_is_neutral(self) -> None:
        svg = verified_tasks_badge(0, 0)
        self.assertEqual(_texts(svg)[1], "0/0")
        self.assertEqual(_value_fill(svg), "#555")

    def test_verified_tasks_rejects_invalid_counts(self) -> None:
        for completed, total in ((-1, 3), (4, 3), (1.0, 3), (True, 3), (1, None)):
            with self.subTest(completed=completed, total=total):
                with self.assertRaises(ValueError):
                    verified_tasks_badge(completed, total)

    def test_repo_ready_grade(self) -> None:
        for grade, color in GRADE_COLORS.items():
            with self.subTest(grade=grade):
                svg = repo_ready_grade_badge(grade)
                self.assertEqual(_texts(svg), ["repo-ready", grade])
                self.assertEqual(_value_fill(svg), color)

    def test_repo_ready_grade_modifiers_and_case(self) -> None:
        svg = repo_ready_grade_badge("b+")
        self.assertEqual(_texts(svg)[1], "B+")
        self.assertEqual(_value_fill(svg), GRADE_COLORS["B"])

    def test_repo_ready_grade_rejects_invalid(self) -> None:
        for bad in ("E", "", "A++", "AB", " A", None, 1):
            with self.subTest(grade=bad):
                with self.assertRaises(ValueError):
                    repo_ready_grade_badge(bad)


if __name__ == "__main__":
    unittest.main()
