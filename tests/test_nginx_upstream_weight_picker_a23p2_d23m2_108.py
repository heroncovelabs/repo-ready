import unittest

from repo_ready.nginx_upstream_weight_picker_a23p2_d23m2_108 import (
    Server,
    UpstreamError,
    parse_servers,
    pick_sequence,
)


class TestParse(unittest.TestCase):
    def test_basic(self) -> None:
        text = "# c\nserver a:80 weight=5;\n\nb:80 down\nc:80 # x\n"
        self.assertEqual(
            parse_servers(text),
            [Server("a:80", 5), Server("b:80", 1, True), Server("c:80", 1)],
        )

    def test_errors(self) -> None:
        bad = [
            "",
            "# only comment",
            "server",
            "a:80 weight=0",
            "a:80 weight=x",
            "a:80 weight=",
            "a:80 weight=-1",
            "a:80 bogus",
            "a:80 weight=1 weight=2",
            "a:80 down down",
            "a:80\na:80",
            "weight=3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(UpstreamError):
                    parse_servers(text)

    def test_non_string(self) -> None:
        with self.assertRaises(UpstreamError):
            parse_servers(None)  # type: ignore[arg-type]


class TestPick(unittest.TestCase):
    def test_nginx_sequence(self) -> None:
        s = parse_servers("a weight=5\nb weight=1\nc weight=1")
        self.assertEqual(
            pick_sequence(s, 7), ["a", "a", "b", "a", "c", "a", "a"]
        )

    def test_down_excluded(self) -> None:
        s = parse_servers("a weight=2\nb weight=9 down\nc")
        self.assertEqual(pick_sequence(s, 6), ["a", "c", "a", "a", "c", "a"])

    def test_deterministic_and_zero(self) -> None:
        s = parse_servers("a\nb")
        self.assertEqual(pick_sequence(s, 4), ["a", "b", "a", "b"])
        self.assertEqual(pick_sequence(s, 4), pick_sequence(s, 4))
        self.assertEqual(pick_sequence(s, 0), [])

    def test_errors(self) -> None:
        with self.assertRaises(UpstreamError):
            pick_sequence([Server("a", 1, True)], 1)
        with self.assertRaises(UpstreamError):
            pick_sequence([], 1)
        with self.assertRaises(UpstreamError):
            pick_sequence([Server("a")], -1)
        with self.assertRaises(UpstreamError):
            pick_sequence([Server("a")], True)
        with self.assertRaises(UpstreamError):
            pick_sequence([Server("a", 0)], 1)


if __name__ == "__main__":
    unittest.main()
