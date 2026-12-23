import unittest

from repo_ready.etag_conditional_evaluator_n23p1 import evaluate_preconditions


class TestEtagConditionalEvaluator(unittest.TestCase):
    def test_no_preconditions_proceeds(self) -> None:
        for current in ('"a"', 'W/"a"', None):
            self.assertEqual(evaluate_preconditions("GET", current), 200)

    def test_if_match_uses_strong_comparison(self) -> None:
        cases = [
            ('"a"', '"a"', 200),
            ('"a"', '"b"', 412),
            ('"a"', 'W/"a"', 412),
            ('W/"a"', '"a"', 412),
            ('W/"a"', 'W/"a"', 412),
            ('"a"', 'W/"a", "a"', 200),
        ]
        for current, header, expected in cases:
            with self.subTest(current=current, header=header):
                self.assertEqual(
                    evaluate_preconditions("PUT", current, if_match=header), expected
                )

    def test_if_none_match_uses_weak_comparison(self) -> None:
        for current in ('"a"', 'W/"a"'):
            for header in ('"a"', 'W/"a"', '"x", W/"a"'):
                with self.subTest(current=current, header=header):
                    self.assertEqual(
                        evaluate_preconditions("GET", current, if_none_match=header), 304
                    )
        self.assertEqual(
            evaluate_preconditions("GET", '"a"', if_none_match='"b"'), 200
        )

    def test_if_none_match_status_depends_on_method(self) -> None:
        cases = {"GET": 304, "HEAD": 304, "PUT": 412, "DELETE": 412, "get": 412}
        for method, expected in cases.items():
            with self.subTest(method=method):
                self.assertEqual(
                    evaluate_preconditions(method, '"a"', if_none_match='"a"'), expected
                )

    def test_wildcard(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", 'W/"a"', if_match=" * "), 200)
        self.assertEqual(evaluate_preconditions("PUT", None, if_match="*"), 412)
        self.assertEqual(evaluate_preconditions("PUT", '"a"', if_none_match="*"), 412)
        self.assertEqual(evaluate_preconditions("GET", '"a"', if_none_match="*"), 304)
        self.assertEqual(evaluate_preconditions("PUT", None, if_none_match="*"), 200)

    def test_missing_representation(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_match='"a"'), 412)
        self.assertEqual(evaluate_preconditions("GET", None, if_none_match='"a"'), 200)

    def test_if_match_is_evaluated_first(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"a"', if_match='"b"', if_none_match='"a"'),
            412,
        )
        self.assertEqual(
            evaluate_preconditions("GET", '"a"', if_match='"a"', if_none_match='"a"'),
            304,
        )
        self.assertEqual(
            evaluate_preconditions("PUT", '"a"', if_match='"a"', if_none_match='"b"'),
            200,
        )

    def test_ignored_methods(self) -> None:
        for method in ("CONNECT", "OPTIONS", "TRACE"):
            with self.subTest(method=method):
                self.assertEqual(
                    evaluate_preconditions(
                        method, '"a"', if_match='"b"', if_none_match="*"
                    ),
                    200,
                )

    def test_list_syntax(self) -> None:
        for header in (',"a"', '"a",', ' "x" ,, \t"a" ', '"x","a"'):
            with self.subTest(header=header):
                self.assertEqual(
                    evaluate_preconditions("PUT", '"a"', if_match=header), 200
                )

    def test_commas_and_empty_opaque_tags(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"a,b"', if_match='"a,b"'), 200)
        self.assertEqual(evaluate_preconditions("PUT", '"a"', if_match='"a,b"'), 412)
        self.assertEqual(evaluate_preconditions("PUT", '""', if_match='""'), 200)

    def test_empty_header_matches_nothing(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"a"', if_match=""), 412)
        self.assertEqual(evaluate_preconditions("PUT", '"a"', if_none_match=""), 200)

    def test_malformed_headers_raise(self) -> None:
        bad = ("a", '"a', '"a" "b"', 'w/"a"', 'W/ "a"', '*, "a"', '"a b"', '"a"\n')
        for header in bad:
            for name in ("if_match", "if_none_match"):
                with self.subTest(name=name, header=header):
                    with self.assertRaises(ValueError):
                        evaluate_preconditions("PUT", '"a"', **{name: header})

    def test_malformed_current_etag_raises(self) -> None:
        for current in ("", "a", "*", ' "a"', '"a"\n', '"a", "b"'):
            with self.subTest(current=current):
                with self.assertRaises(ValueError):
                    evaluate_preconditions("GET", current)


if __name__ == "__main__":
    unittest.main()
