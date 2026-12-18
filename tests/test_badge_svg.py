import unittest
import xml.etree.ElementTree as ET

from repo_ready.badge_svg import (
    AMBER,
    DEFAULT_LABEL,
    GREEN,
    MAX_LABEL_LENGTH,
    RED,
    render_readiness_badge,
    score_color,
    xml_escape,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


class TestScoreColor(unittest.TestCase):
    def test_thresholds(self) -> None:
        expected = {
            100: GREEN,
            94: GREEN,
            80: GREEN,
            79: AMBER,
            50: AMBER,
            49: RED,
            0: RED,
        }
        for score, color in expected.items():
            with self.subTest(score=score):
                self.assertEqual(score_color(score), color)

    def test_rejects_invalid_scores(self) -> None:
        for score in (-1, 101, 94.0, True, "94", None):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    score_color(score)


class TestXmlEscape(unittest.TestCase):
    def test_escapes_all_special_characters(self) -> None:
        self.assertEqual(xml_escape("""a&b<c>d"e'f"""), "a&amp;b&lt;c&gt;d&quot;e&apos;f")

    def test_leaves_plain_and_unicode_text(self) -> None:
        self.assertEqual(xml_escape("Ormas Ready ✓\tok\n"), "Ormas Ready ✓\tok\n")

    def test_escapes_existing_entities_literally(self) -> None:
        self.assertEqual(xml_escape("&amp;"), "&amp;amp;")

    def test_rejects_characters_invalid_in_xml(self) -> None:
        for text in ("a\x00b", "\x1b[31m", "x\x0bz", "\ud800", "\U0000FFFF"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    xml_escape(text)


class TestRenderReadinessBadge(unittest.TestCase):
    def test_happy_path_structure(self) -> None:
        svg = render_readiness_badge(94)
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, f"{SVG_NS}svg")
        self.assertEqual(root.get("height"), "20")
        self.assertEqual(root.get("aria-label"), "Ormas Ready: 94/100")
        self.assertEqual(root.find(f"{SVG_NS}title").text, "Ormas Ready: 94/100")
        texts = [node.text for node in root.iter(f"{SVG_NS}text")]
        self.assertEqual(texts, [DEFAULT_LABEL, "94/100"])
        rects = root.findall(f"{SVG_NS}rect")
        self.assertEqual([rect.get("fill") for rect in rects], ["#555", GREEN])

    def test_widths_are_consistent(self) -> None:
        root = ET.fromstring(render_readiness_badge(94))
        label_rect, message_rect = root.findall(f"{SVG_NS}rect")
        label_width = int(label_rect.get("width"))
        message_width = int(message_rect.get("width"))
        self.assertEqual(label_width, len(DEFAULT_LABEL) * 7 + 10)
        self.assertEqual(message_width, len("94/100") * 7 + 10)
        self.assertEqual(message_rect.get("x"), str(label_width))
        self.assertEqual(int(root.get("width")), label_width + message_width)

    def test_color_follows_score(self) -> None:
        for score, color in ((94, GREEN), (65, AMBER), (12, RED)):
            with self.subTest(score=score):
                root = ET.fromstring(render_readiness_badge(score))
                self.assertEqual(root.findall(f"{SVG_NS}rect")[1].get("fill"), color)

    def test_boundary_scores(self) -> None:
        for score in (0, 100):
            with self.subTest(score=score):
                root = ET.fromstring(render_readiness_badge(score))
                texts = [node.text for node in root.iter(f"{SVG_NS}text")]
                self.assertEqual(texts[1], f"{score}/100")

    def test_deterministic_output(self) -> None:
        self.assertEqual(render_readiness_badge(94), render_readiness_badge(94))
        self.assertTrue(render_readiness_badge(94).endswith("</g></svg>\n"))

    def test_custom_label_is_escaped(self) -> None:
        label = """<script>&"'"""
        svg = render_readiness_badge(70, label=label)
        self.assertNotIn("<script>", svg)
        self.assertIn("&lt;script&gt;&amp;&quot;&apos;", svg)
        root = ET.fromstring(svg)
        self.assertEqual(root.get("aria-label"), f"{label}: 70/100")
        self.assertEqual(next(root.iter(f"{SVG_NS}text")).text, label)

    def test_attribute_injection_is_neutralized(self) -> None:
        svg = render_readiness_badge(90, label='x" onload="alert(1)')
        root = ET.fromstring(svg)
        self.assertIsNone(root.get("onload"))

    def test_rejects_invalid_label(self) -> None:
        for label in ("", "   ", None, 42, "a" * (MAX_LABEL_LENGTH + 1), "bad\x07"):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    render_readiness_badge(94, label=label)

    def test_accepts_label_at_max_length(self) -> None:
        label = "a" * MAX_LABEL_LENGTH
        root = ET.fromstring(render_readiness_badge(94, label=label))
        self.assertEqual(next(root.iter(f"{SVG_NS}text")).text, label)

    def test_rejects_invalid_score(self) -> None:
        for score in (-5, 101, 94.5, False, "94"):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    render_readiness_badge(score)


if __name__ == "__main__":
    unittest.main()
