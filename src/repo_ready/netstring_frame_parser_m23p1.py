"""DJB netstring framing: a strict encoder and an incremental streaming decoder.

A netstring frames a byte payload as ``<length>:<payload>,`` where ``length``
is the payload size in bytes written in ASCII decimal.  The strict rules
enforced here are:

* the length is one or more ASCII digits with no sign, no whitespace and no
  leading zeros (``0`` itself is the only length starting with ``0``);
* at most :data:`MAX_LENGTH_DIGITS` digits are accepted in a length prefix;
* the length is followed by exactly one ``:`` and the payload is followed by
  exactly one trailing ``,`` (the trailing comma is validated, not skipped).

:func:`encode_netstring` produces a single frame.  :class:`NetstringDecoder`
accepts input in arbitrary chunks and yields each frame as soon as it is
complete.  Malformed input raises :class:`NetstringError`; once the decoder has
failed it stays failed and rejects further input.
"""

from __future__ import annotations

__all__ = [
    "MAX_LENGTH_DIGITS",
    "NetstringDecoder",
    "NetstringError",
    "decode_netstrings",
    "encode_netstring",
]

MAX_LENGTH_DIGITS = 10

_COLON = ord(":")
_COMMA = ord(",")
_ZERO = ord("0")
_NINE = ord("9")

_Bytes = bytes | bytearray | memoryview


class NetstringError(ValueError):
    """Raised when a byte stream is not a valid sequence of netstrings."""


def encode_netstring(payload: _Bytes) -> bytes:
    """Return the netstring frame ``<len>:<payload>,`` for ``payload``.

    Raises:
        TypeError: if ``payload`` is not bytes, bytearray or memoryview.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes, bytearray or memoryview")
    data = bytes(payload)
    return str(len(data)).encode("ascii") + b":" + data + b","


class NetstringDecoder:
    """Incremental decoder that turns a byte stream into netstring payloads.

    Call :meth:`feed` with each chunk received; it returns the payloads whose
    frames were completed by that chunk, in stream order.  Call :meth:`finish`
    once the stream is over; it raises if a frame is still incomplete.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._error: str | None = None

    @property
    def buffered(self) -> int:
        """Number of bytes received but not yet part of a complete frame."""
        return len(self._buffer)

    def _fail(self, message: str) -> NetstringError:
        self._error = message
        return NetstringError(message)

    def feed(self, data: _Bytes) -> list[bytes]:
        """Consume ``data`` and return the payloads completed by it.

        Raises:
            TypeError: if ``data`` is not bytes, bytearray or memoryview.
            NetstringError: if the stream is malformed.  The decoder is then
                unusable and every later call raises the same error.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes, bytearray or memoryview")
        if self._error is not None:
            raise NetstringError(self._error)
        self._buffer.extend(data)

        frames: list[bytes] = []
        while True:
            frame = self._take_frame()
            if frame is None:
                return frames
            frames.append(frame)

    def _take_frame(self) -> bytes | None:
        """Remove and return one complete frame from the buffer, if present."""
        buf = self._buffer
        digits = 0
        while digits < len(buf) and _ZERO <= buf[digits] <= _NINE:
            digits += 1

        if digits > MAX_LENGTH_DIGITS:
            raise self._fail(
                f"length prefix longer than {MAX_LENGTH_DIGITS} digits"
            )
        if digits == len(buf):
            return None  # need more bytes to read the length
        if digits == 0:
            raise self._fail(f"expected a length digit, found {buf[0]!r}")
        if buf[digits] != _COLON:
            raise self._fail(
                f"expected ':' after length, found {buf[digits]!r}"
            )
        if digits > 1 and buf[0] == _ZERO:
            raise self._fail("length prefix has a leading zero")

        length = int(bytes(buf[:digits]))
        end = digits + 1 + length
        if len(buf) < end + 1:
            return None  # payload or trailing comma still incomplete
        if buf[end] != _COMMA:
            raise self._fail(
                f"expected ',' after {length}-byte payload, found {buf[end]!r}"
            )

        payload = bytes(buf[digits + 1 : end])
        del buf[: end + 1]
        return payload

    def finish(self) -> None:
        """Declare the end of the stream.

        Raises:
            NetstringError: if the decoder has failed, or if a frame is still
                incomplete.
        """
        if self._error is not None:
            raise NetstringError(self._error)
        if self._buffer:
            raise NetstringError(
                f"stream ended inside a frame with {len(self._buffer)} byte(s) pending"
            )


def decode_netstrings(data: _Bytes) -> tuple[bytes, ...]:
    """Decode a complete byte string holding zero or more netstring frames.

    Raises:
        TypeError: if ``data`` is not bytes, bytearray or memoryview.
        NetstringError: if the data is malformed or ends inside a frame.
    """
    decoder = NetstringDecoder()
    frames = decoder.feed(data)
    decoder.finish()
    return tuple(frames)
