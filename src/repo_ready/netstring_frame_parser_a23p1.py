"""DJB netstring framing: encoder and incremental streaming decoder.

A netstring is ``<length>:<payload>,`` where ``<length>`` is the payload size
in bytes written as ASCII decimal digits without leading zeros (``0`` itself
is allowed). See https://cr.yp.to/proto/netstrings.txt.

The decoder is strict: it rejects non-digit or empty length prefixes, leading
zeros, lengths above an optional limit, and frames whose payload is not
followed by exactly one trailing comma. Errors are raised as soon as the bytes
seen so far prove the stream invalid, without waiting for more input.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

__all__ = [
    "NetstringError",
    "NetstringDecoder",
    "encode_netstring",
    "encode_netstrings",
    "decode_netstring",
    "decode_netstrings",
]

# Upper bound on length-prefix digits when no explicit limit is configured;
# no real payload can reach 10**20 bytes.
_MAX_HEADER_DIGITS = 20

_COLON = ord(":")
_COMMA = ord(",")
_ZERO = ord("0")
_NINE = ord("9")


class NetstringError(ValueError):
    """Raised when input cannot be encoded or decoded as a netstring."""


def _require_bytes(value: object, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be bytes-like, got {type(value).__name__}")
    return bytes(value)


def _validate_max_length(max_length: Optional[int]) -> Optional[int]:
    if max_length is None:
        return None
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int or None")
    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    return max_length


def encode_netstring(payload: bytes) -> bytes:
    """Encode a single payload as a netstring."""
    data = _require_bytes(payload, "payload")
    return b"%d:%s," % (len(data), data)


def encode_netstrings(payloads: Iterable[bytes]) -> bytes:
    """Encode payloads as consecutive netstrings, preserving order."""
    return b"".join(encode_netstring(payload) for payload in payloads)


def _parse_frame(
    buf: bytes, start: int, max_length: Optional[int], base: int = 0
) -> Optional[Tuple[bytes, int]]:
    """Parse one frame at ``buf[start:]``.

    Returns ``(payload, next_offset)`` for a complete frame, ``None`` if more
    bytes are needed, and raises :class:`NetstringError` on invalid input.
    ``base`` is the stream position of ``buf[0]``, used in error messages.
    """
    max_digits = _MAX_HEADER_DIGITS if max_length is None else len(str(max_length))
    end = len(buf)
    pos = start
    while pos < end and _ZERO <= buf[pos] <= _NINE:
        pos += 1
    digits = buf[start:pos]

    if len(digits) > 1 and digits[0] == _ZERO:
        raise NetstringError(f"length prefix has leading zero at offset {base + start}")
    if len(digits) > max_digits:
        raise NetstringError(f"length prefix too long at offset {base + start}")
    if digits and max_length is not None and int(digits) > max_length:
        raise NetstringError(
            f"length {int(digits)} exceeds max_length {max_length}"
            f" at offset {base + start}"
        )
    if pos == end:
        return None
    if buf[pos] != _COLON:
        raise NetstringError(
            f"unexpected byte {buf[pos:pos + 1]!r} in length prefix"
            f" at offset {base + pos}"
        )
    if not digits:
        raise NetstringError(f"missing length prefix at offset {base + start}")

    length = int(digits)
    payload_start = pos + 1
    comma_pos = payload_start + length
    if comma_pos >= end:
        return None
    if buf[comma_pos] != _COMMA:
        raise NetstringError(
            f"expected ',' at offset {base + comma_pos},"
            f" got {buf[comma_pos:comma_pos + 1]!r}"
        )
    return buf[payload_start:comma_pos], comma_pos + 1


class NetstringDecoder:
    """Incremental netstring decoder for chunked byte streams.

    Feed arbitrary chunks with :meth:`feed`; each call returns the payloads
    completed by that chunk. Call :meth:`close` at end of stream to ensure no
    partial frame is left. After any error the decoder refuses further input.
    """

    def __init__(self, max_length: Optional[int] = None) -> None:
        self._max_length = _validate_max_length(max_length)
        self._buffer = b""
        self._consumed = 0
        self._failed = False
        self._closed = False

    @property
    def buffered(self) -> int:
        """Number of bytes held for an incomplete frame."""
        return len(self._buffer)

    def feed(self, data: bytes) -> List[bytes]:
        """Consume ``data`` and return the payloads it completes, in order."""
        chunk = _require_bytes(data, "data")
        if self._failed:
            raise NetstringError("decoder is in a failed state")
        if self._closed:
            raise NetstringError("decoder is closed")

        buf = self._buffer + chunk
        frames: List[bytes] = []
        offset = 0
        try:
            while offset < len(buf):
                parsed = _parse_frame(buf, offset, self._max_length, self._consumed)
                if parsed is None:
                    break
                payload, offset = parsed
                frames.append(payload)
        except NetstringError:
            self._failed = True
            self._buffer = b""
            raise
        self._consumed += offset
        self._buffer = buf[offset:]
        return frames

    def close(self) -> None:
        """Mark end of stream; raise if a partial frame remains buffered."""
        if self._failed:
            raise NetstringError("decoder is in a failed state")
        self._closed = True
        if self._buffer:
            raise NetstringError(
                f"truncated netstring: {len(self._buffer)} trailing bytes"
                f" at stream offset {self._consumed}"
            )


def decode_netstrings(data: bytes, max_length: Optional[int] = None) -> List[bytes]:
    """Decode a complete buffer of zero or more consecutive netstrings."""
    decoder = NetstringDecoder(max_length=max_length)
    frames = decoder.feed(data)
    decoder.close()
    return frames


def decode_netstring(data: bytes, max_length: Optional[int] = None) -> bytes:
    """Decode a buffer holding exactly one netstring and return its payload."""
    buf = _require_bytes(data, "data")
    parsed = _parse_frame(buf, 0, _validate_max_length(max_length))
    if parsed is None:
        raise NetstringError("truncated netstring")
    payload, end = parsed
    if end != len(buf):
        raise NetstringError(f"unexpected trailing data at offset {end}")
    return payload
