"""Standard American Soundex codes for ASCII alphabetic words.

``soundex`` returns a letter followed by three digits, following the rules used
by the US National Archives:

* the first letter is kept (uppercased);
* later consonants are coded 1 to 6, and A, E, I, O, U, Y, H and W are not coded;
* adjacent letters with the same code are coded once, including the first letter;
* H and W do not separate letters with the same code, but vowels and Y do;
* the result is truncated or padded with zeros to four characters.

Input is case-insensitive, identical input always yields identical output, and
only the standard library is used.
"""

from __future__ import annotations

__all__ = ["CODE_LENGTH", "soundex"]

CODE_LENGTH = 4

_DIGITS = {
    letter: digit
    for digit, letters in (
        ("1", "BFPV"),
        ("2", "CGJKQSXZ"),
        ("3", "DT"),
        ("4", "L"),
        ("5", "MN"),
        ("6", "R"),
    )
    for letter in letters
}
# Letters that are skipped without ending a run of the same code.
_TRANSPARENT = frozenset("HW")


def soundex(word: str) -> str:
    """Return the 4-character American Soundex code of ``word``.

    ``word`` must be a non-empty string of ASCII letters only; otherwise
    ``ValueError`` is raised.  Spaces, hyphens and apostrophes are not stripped.
    """
    # isascii() is checked before upper(), which maps some non-ASCII
    # characters (such as the dotless i) to ASCII letters.
    if not isinstance(word, str) or not (word.isascii() and word.isalpha()):
        raise ValueError("word must be a non-empty string of ASCII letters")
    letters = word.upper()
    code = letters[0]
    previous = _DIGITS.get(letters[0])
    for letter in letters[1:]:
        if letter in _TRANSPARENT:
            continue
        digit = _DIGITS.get(letter)
        if digit is not None and digit != previous:
            code += digit
            if len(code) == CODE_LENGTH:
                break
        previous = digit
    return code.ljust(CODE_LENGTH, "0")
