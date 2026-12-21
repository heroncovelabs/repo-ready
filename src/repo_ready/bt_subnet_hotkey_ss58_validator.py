"""Offline, deterministic validation of SS58-encoded subnet hotkeys.

An SS58 address is the base58 encoding of ``prefix || public_key || checksum``
where:

- ``prefix`` is one byte for network identifiers ``0..63`` or two bytes for
  identifiers ``64..16383`` (first byte ``64..127``); first bytes ``>= 128``
  are reserved and rejected;
- ``public_key`` is the 32-byte hotkey account id;
- ``checksum`` is the first two bytes of
  ``blake2b-512(b"SS58PRE" || prefix || public_key)``.

:func:`validate_hotkey` never touches the network and never raises on bad
input: every problem is reported as a stable issue code in a
:class:`HotkeyValidation`, so the same input always yields the same result in
a public repo or a private repo alike.  Only :mod:`hashlib` from the standard
library is used.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
DEFAULT_SS58_PREFIX = 42
PUBLIC_KEY_LENGTH = 32
CHECKSUM_LENGTH = 2
MAX_ADDRESS_LENGTH = 50
MAX_PREFIX = 16383

_CHECKSUM_PREAMBLE = b"SS58PRE"
_BASE58_INDEX = {char: index for index, char in enumerate(BASE58_ALPHABET)}
_RESERVED_PREFIXES = frozenset({46, 47})

ISSUE_NOT_A_STRING = "not_a_string"
ISSUE_EMPTY = "empty"
ISSUE_WHITESPACE = "whitespace"
ISSUE_TOO_LONG = "too_long"
ISSUE_INVALID_CHARACTER = "invalid_character"
ISSUE_RESERVED_PREFIX = "reserved_prefix"
ISSUE_INVALID_LENGTH = "invalid_length"
ISSUE_BAD_CHECKSUM = "bad_checksum"
ISSUE_PREFIX_MISMATCH = "prefix_mismatch"


@dataclass(frozen=True)
class HotkeyValidation:
    """Result of :func:`validate_hotkey`.

    ``issues`` holds issue codes in check order and ``invalid_characters``
    lists ``(position, character)`` pairs outside the base58 alphabet.
    ``prefix`` and ``public_key`` are only set once the payload has been
    decoded with a well-formed prefix and a correct length.
    """

    address: str
    issues: tuple[str, ...]
    invalid_characters: tuple[tuple[int, str], ...] = ()
    prefix: int | None = None
    public_key: bytes | None = None

    @property
    def valid(self) -> bool:
        """Return ``True`` when no issue was found."""
        return not self.issues


class SS58Error(ValueError):
    """Raised by the strict helpers on malformed input."""


def b58decode(text: str) -> bytes:
    """Decode a base58 string; raise :class:`SS58Error` on a foreign character."""
    number = 0
    for position, char in enumerate(text):
        digit = _BASE58_INDEX.get(char)
        if digit is None:
            raise SS58Error(f"invalid base58 character {char!r} at position {position}")
        number = number * 58 + digit
    leading_zeros = len(text) - len(text.lstrip("1"))
    body = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    return b"\x00" * leading_zeros + body


def b58encode(data: bytes) -> str:
    """Encode bytes as base58, keeping leading zero bytes as ``"1"``."""
    number = int.from_bytes(data, "big")
    chars: list[str] = []
    while number:
        number, remainder = divmod(number, 58)
        chars.append(BASE58_ALPHABET[remainder])
    leading_zeros = len(data) - len(data.lstrip(b"\x00"))
    return "1" * leading_zeros + "".join(reversed(chars))


def _encode_prefix(prefix: int) -> bytes:
    if prefix < 64:
        return bytes([prefix])
    first = ((prefix & 0b1111_1100) >> 2) | 0b0100_0000
    second = (prefix >> 8) | ((prefix & 0b0000_0011) << 6)
    return bytes([first, second])


def _decode_prefix(payload: bytes) -> tuple[int, int] | None:
    """Return ``(prefix, prefix_length)`` or ``None`` for a reserved first byte."""
    first = payload[0]
    if first < 64:
        return first, 1
    if first >= 128:
        return None
    second = payload[1]
    prefix = ((first & 0b0011_1111) << 2) | (second >> 6) | ((second & 0b0011_1111) << 8)
    return prefix, 2


def _checksum(body: bytes) -> bytes:
    return hashlib.blake2b(_CHECKSUM_PREAMBLE + body, digest_size=64).digest()[:CHECKSUM_LENGTH]


def encode_hotkey(public_key: bytes, prefix: int = DEFAULT_SS58_PREFIX) -> str:
    """Encode a 32-byte public key as an SS58 address with ``prefix``."""
    if len(public_key) != PUBLIC_KEY_LENGTH:
        raise SS58Error(f"public key must be {PUBLIC_KEY_LENGTH} bytes, got {len(public_key)}")
    if not 0 <= prefix <= MAX_PREFIX or prefix in _RESERVED_PREFIXES:
        raise SS58Error(f"unsupported SS58 prefix {prefix}")
    body = _encode_prefix(prefix) + public_key
    return b58encode(body + _checksum(body))


def validate_hotkey(
    address: object, expected_prefix: int | None = DEFAULT_SS58_PREFIX
) -> HotkeyValidation:
    """Validate an SS58 hotkey's format, length, alphabet, checksum and prefix.

    Pass ``expected_prefix=None`` to accept any well-formed network prefix.
    """
    if not isinstance(address, str):
        return HotkeyValidation(address=repr(address), issues=(ISSUE_NOT_A_STRING,))
    if not address:
        return HotkeyValidation(address=address, issues=(ISSUE_EMPTY,))
    if address != address.strip() or any(char.isspace() for char in address):
        return HotkeyValidation(address=address, issues=(ISSUE_WHITESPACE,))
    if len(address) > MAX_ADDRESS_LENGTH:
        return HotkeyValidation(address=address, issues=(ISSUE_TOO_LONG,))

    invalid = tuple(
        (position, char) for position, char in enumerate(address) if char not in _BASE58_INDEX
    )
    if invalid:
        return HotkeyValidation(
            address=address, issues=(ISSUE_INVALID_CHARACTER,), invalid_characters=invalid
        )

    payload = b58decode(address)
    key_and_checksum = PUBLIC_KEY_LENGTH + CHECKSUM_LENGTH
    if len(payload) not in (1 + key_and_checksum, 2 + key_and_checksum):
        return HotkeyValidation(address=address, issues=(ISSUE_INVALID_LENGTH,))
    decoded_prefix = _decode_prefix(payload)
    if decoded_prefix is None:
        return HotkeyValidation(address=address, issues=(ISSUE_RESERVED_PREFIX,))
    prefix, prefix_length = decoded_prefix
    if len(payload) != prefix_length + key_and_checksum:
        return HotkeyValidation(address=address, issues=(ISSUE_INVALID_LENGTH,))
    if prefix in _RESERVED_PREFIXES:
        return HotkeyValidation(address=address, issues=(ISSUE_RESERVED_PREFIX,))

    body, checksum = payload[:-CHECKSUM_LENGTH], payload[-CHECKSUM_LENGTH:]
    issues: list[str] = []
    if _checksum(body) != checksum:
        issues.append(ISSUE_BAD_CHECKSUM)
    if expected_prefix is not None and prefix != expected_prefix:
        issues.append(ISSUE_PREFIX_MISMATCH)
    return HotkeyValidation(
        address=address,
        issues=tuple(issues),
        prefix=prefix,
        public_key=body[prefix_length:],
    )


def is_valid_hotkey(address: object, expected_prefix: int | None = DEFAULT_SS58_PREFIX) -> bool:
    """Return ``True`` when :func:`validate_hotkey` reports no issue."""
    return validate_hotkey(address, expected_prefix).valid
