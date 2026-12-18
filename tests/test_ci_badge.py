import json
import unittest
import xml.etree.ElementTree as ET

from repo_ready.ci_badge import GRADE_COLORS, render_scorecard_svg, render_shield_json

SVG_NS = "{http://www.w3.org/2000/svg}"


class TestRenderShieldJson(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            render_shield_json("repo-ready", 87.5, "B"),
            {
                "schemaVersion": 1,
                "label": "repo-ready",
                "message": "87.5/100 (B)",
                "color": "green",
            },
        )

    def test_color_tiers(self) -> None:
        expected = {
            "A": "brightgreen",
            "B": "green",
            "C": "yellow",
            "D": "orange",
            "F": "red",
        }
        for grade, color in expected.items():
            with self.subTest(grade=grade):
                self.assertEqual(render_shield_json("ci", 50, grade)["color"], color)

    def test_grade_is_normalized(self) -> None:
        payload = render_shield_json("ci", 95, " a ")
        self.assertEqual(payload["message"], "95.0/100 (A)")
        self.assertEqual(payload["color"], "brightgreen")

    def test_score_bounds_and_formatting(self) -> None:
        self.assertEqual(render_shield_json("ci", 0, "F")["message"], "0.0/100 (F)")
        self.assertEqual(render_shield_json("ci", 100, "A")["message"], "100.0/100 (A)")
        self.assertEqual(render_shield_json("ci", 66.66, "D")["message"], "66.7/100 (D)")

    def test_label_is_kept_verbatim_and_serializable(self) -> None:
        payload = render_shield_json('a<b>&"c"', 70, "C")
        self.assertEqual(payload["label"], 'a<b>&"c"')
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_invalid_inputs(self) -> None:
        cases = [
            ("", 50, "C"),
            ("   ", 50, "C"),
            (None, 50, "C"),
            ("ci", -0.1, "F"),
            ("ci", 100.1, "A"),
            ("ci", float("nan"), "A"),
            ("ci", float("inf"), "A"),
            ("ci", True, "A"),
            ("ci", "90", "A"),
            ("ci", 50, "E"),
            ("ci", 50, ""),
            ("ci", 50, None),
        ]
        for label, score, grade in cases:
            with self.subTest(label=label, score=score, grade=grade):
                with self.assertRaises(ValueError):
                    render_shield_json(label, score, grade)
                with self.assertRaises(ValueError):
                    render_scorecard_svg(label, score, grade)


class TestRenderScorecardSvg(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        self.assertEqual(
            render_scorecard_svg("repo-ready", 87.5, "B"),
            '<svg xmlns="http://www.w3.org/2000/svg" width="174" height="20" '
            'role="img" aria-label="repo-ready: 87.5/100 (B)">'
            "<title>repo-ready: 87.5/100 (B)</title>"
            '<rect width="80" height="20" fill="#555"/>'
            '<rect x="80" width="94" height="20" fill="#97ca00"/>'
            '<g fill="#fff" text-anchor="middle" '
            'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">'
            '<text x="40" y="14">repo-ready</text>'
            '<text x="127" y="14">87.5/100 (B)</text>'
            "</g></svg>\n",
        )

    def test_is_deterministic(self) -> None:
        self.assertEqual(
            render_scorecard_svg("ci", 91, "A"), render_scorecard_svg("ci", 91, "A")
        )

    def test_fill_color_per_grade(self) -> None:
        for grade, (_, hex_color) in GRADE_COLORS.items():
            with self.subTest(grade=grade):
                root = ET.fromstring(render_scorecard_svg("ci", 50, grade))
                rects = root.findall(f"{SVG_NS}rect")
                self.assertEqual(rects[1].get("fill"), hex_color)

    def test_special_characters_are_escaped(self) -> None:
        label = 'a<b>&"c\''
        output = render_scorecard_svg(label, 42, "F")
        self.assertNotIn("<b>", output)
        self.assertIn("a&lt;b&gt;&amp;&quot;c&#x27;", output)
        root = ET.fromstring(output)
        self.assertEqual(root.get("aria-label"), f"{label}: 42.0/100 (F)")
        self.assertEqual(root.find(f"{SVG_NS}title").text, f"{label}: 42.0/100 (F)")
        texts = [node.text for node in root.iter(f"{SVG_NS}text")]
        self.assertEqual(texts, [label, "42.0/100 (F)"])

    def test_width_grows_with_label(self) -> None:
        short = ET.fromstring(render_scorecard_svg("ci", 50, "C"))
        long = ET.fromstring(render_scorecard_svg("continuous-integration", 50, "C"))
        self.assertLess(int(short.get("width")), int(long.get("width")))

    def test_half_pixel_text_position(self) -> None:
        root = ET.fromstring(render_scorecard_svg("abc", 50, "C"))
        self.assertEqual(root.findall(f"{SVG_NS}g/{SVG_NS}text")[0].get("x"), "15.5")


if __name__ == "__main__":
    unittest.main()
