import unittest

from repo_ready.ansi_escape_stripper import strip_ansi

ESC = "\x1b"
BEL = "\x07"
ST = ESC + "\\"


class TestStripAnsiHappyPaths(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(strip_ansi("hello world"), "hello world")

    def test_empty_string(self) -> None:
        self.assertEqual(strip_ansi(""), "")

    def test_sgr_colour_codes_removed(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[31mERROR{ESC}[0m: boom"), "ERROR: boom")

    def test_sgr_multiple_params(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[1;38;5;208mwarn{ESC}[m"), "warn")

    def test_cursor_and_erase_sequences(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[2K{ESC}[1A{ESC}[10;20H line"), " line")

    def test_private_mode_csi(self) -> None:
        # ``?`` is a private parameter byte (0x3F) and ``l``/``h`` are finals.
        self.assertEqual(strip_ansi(f"{ESC}[?25lbusy{ESC}[?25h"), "busy")

    def test_csi_with_intermediate_bytes(self) -> None:
        # Space (0x20) is an intermediate byte, ``q`` the final (DECSCUSR).
        self.assertEqual(strip_ansi(f"{ESC}[2 qX"), "X")

    def test_osc_terminated_by_bel(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;my title{BEL}done"), "done")

    def test_osc_terminated_by_st(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;my title{ST}done"), "done")

    def test_osc_hyperlink(self) -> None:
        text = f"{ESC}]8;;https://example.com{ST}link{ESC}]8;;{ST}"
        self.assertEqual(strip_ansi(text), "link")

    def test_mixed_csi_and_osc(self) -> None:
        text = f"{ESC}]0;t{BEL}{ESC}[32mok{ESC}[0m"
        self.assertEqual(strip_ansi(text), "ok")

    def test_multiple_sequences_back_to_back(self) -> None:
        text = f"{ESC}[1m{ESC}[4m{ESC}[31mX{ESC}[0m"
        self.assertEqual(strip_ansi(text), "X")

    def test_sequence_only_input(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[0m"), "")

    def test_newlines_and_tabs_preserved(self) -> None:
        text = f"{ESC}[32ma\tb\n{ESC}[0mc\r\n"
        self.assertEqual(strip_ansi(text), "a\tb\nc\r\n")

    def test_osc_does_not_swallow_following_lines(self) -> None:
        # An OSC is single-line; the next line must survive intact.
        text = f"{ESC}]0;title\nnext line"
        self.assertEqual(strip_ansi(text), f"{ESC}]0;title\nnext line")


class TestStripAnsiUnicode(unittest.TestCase):
    def test_utf8_text_preserved(self) -> None:
        self.assertEqual(strip_ansi("héllo wörld"), "héllo wörld")

    def test_cjk_and_emoji_preserved_around_sequences(self) -> None:
        text = f"{ESC}[32m构建成功 ✅{ESC}[0m"
        self.assertEqual(strip_ansi(text), "构建成功 ✅")

    def test_combining_characters_preserved(self) -> None:
        combining = "e\u0301"
        self.assertEqual(strip_ansi(f"{ESC}[1m{combining}{ESC}[0m"), combining)

    def test_osc_title_with_unicode_payload(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;ビルド{BEL}ok"), "ok")

    def test_non_ascii_c1_like_characters_untouched(self) -> None:
        # U+009B (8-bit CSI) is not treated as an escape introducer.
        text = "a\u009b31mb"
        self.assertEqual(strip_ansi(text), text)


class TestStripAnsiEdgeCases(unittest.TestCase):
    def test_bare_escape_left_alone(self) -> None:
        self.assertEqual(strip_ansi(f"a{ESC}b"), f"a{ESC}b")

    def test_escape_followed_by_non_bracket_left_alone(self) -> None:
        # ESC 7 (save cursor) is not CSI or OSC and is out of scope.
        self.assertEqual(strip_ansi(f"{ESC}7x"), f"{ESC}7x")

    def test_truncated_csi_at_end_left_alone(self) -> None:
        self.assertEqual(strip_ansi(f"ok{ESC}[31"), f"ok{ESC}[31")

    def test_csi_bare_introducer_at_end_left_alone(self) -> None:
        self.assertEqual(strip_ansi(f"ok{ESC}["), f"ok{ESC}[")

    def test_unterminated_osc_at_end_left_alone(self) -> None:
        text = f"{ESC}]0;no end"
        self.assertEqual(strip_ansi(text), text)

    def test_unterminated_osc_cut_by_newline_left_alone(self) -> None:
        text = f"{ESC}]0;cut\nafter"
        self.assertEqual(strip_ansi(text), text)

    def test_csi_final_byte_out_of_range_not_matched(self) -> None:
        # 0x7F (DEL) is not a valid CSI final byte.
        text = f"{ESC}[3\x7fx"
        self.assertEqual(strip_ansi(text), text)

    def test_csi_control_char_inside_params_not_matched(self) -> None:
        text = f"{ESC}[3\n1m"
        self.assertEqual(strip_ansi(text), text)

    def test_osc_with_esc_inside_payload_terminates_at_st(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]8;;x{ST}after"), "after")

    def test_repeated_calls_are_deterministic(self) -> None:
        text = f"{ESC}[1mA{ESC}[0m{ESC}]0;t{BEL}B"
        first = strip_ansi(text)
        for _ in range(5):
            self.assertEqual(strip_ansi(text), first)
        self.assertEqual(first, "AB")

    def test_idempotent(self) -> None:
        once = strip_ansi(f"{ESC}[31m{ESC}[1mred{ESC}[0m")
        self.assertEqual(strip_ansi(once), once)


class TestStripAnsiErrors(unittest.TestCase):
    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(b"\x1b[31mred\x1b[0m")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(None)  # type: ignore[arg-type]

    def test_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(42)  # type: ignore[arg-type]

    def test_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(["\x1b[0m"])  # type: ignore[arg-type]

    def test_error_message_names_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "bytes"):
            strip_ansi(b"x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
