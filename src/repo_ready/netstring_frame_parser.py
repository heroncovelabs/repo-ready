"""DJB netstring framing: encoder and incremental streaming decoder.

A netstring frames a byte payload as ``<len>:<payload>,`` where ``<len>`` is the
payload byte length in ASCII decimal without extraneous leading zeros
(see https://cr.yp.to/proto/netstrings.txt). Decoding is strict: the length
prefix must be digits only, the payload must be exactly ``<len>`` bytes and the
frame must end with a comma. Any violation raises :class:`NetstringError`.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = [
    "NetstringDecoder",
    "NetstringError",
    "decode_netstring",
    "decode_netstrings",
    "encode_netstring",
    "encode_netstrings",
]

BytesLike = bytes | bytearray | memoryview

_DIGITS = frozenset(b"0123456789")
_COLON = ord(":")
_COMMA = ord(",")
# Bounds the prefix scan when no max_length is set; 20 digits exceeds any
# length a real stream could carry.
_MAX_PREFIX_DIGITS = 20


class NetstringError(ValueError):
    """Raised when data is not a well-formed netstring stream."""


def _as_bytes(data: object, what: str) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"{what} must be bytes-like, got {type(data).__name__}")
    return bytes(data)


def _check_max_length(max_length: int | None) -> None:
    if max_length is None:
        return
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int or None")
    if max_length < 0:
        raise ValueError("max_length must be non-negative")


def encode_netstring(payload: BytesLike) -> bytes:
    """Return ``payload`` framed as a single netstring."""
    data = _as_bytes(payload, "payload")
    return b"%d:%s," % (len(data), data)


def encode_netstrings(payloads: Iterable[BytesLike]) -> bytes:
    """Return the concatenation of each payload framed as a netstring."""
    return b"".join(encode_netstring(payload) for payload in payloads)


class NetstringDecoder:
    """Incremental decoder that accepts arbitrary chunks of a netstring stream.

    Call :meth:`feed` with each chunk as it arrives; it returns the payloads of
    every frame completed so far. Call :meth:`finish` at end of stream to assert
    no partial frame is left over. After an error the decoder is unusable and
    every further call raises :class:`NetstringError`.
    """

    def __init__(self, max_length: int | None = None) -> None:
        _check_max_length(max_length)
        self._max_length = max_length
        self._buffer = bytearray()
        self._length: int | None = None
        self._error: NetstringError | None = None

    @property
    def buffered(self) -> int:
        """Number of bytes received but not yet emitted as a complete frame."""
        return len(self._buffer)

    @property
    def at_boundary(self) -> bool:
        """True when no partial frame is pending."""
        return not self._buffer and self._length is None

    def feed(self, data: BytesLike) -> list[bytes]:
        """Consume ``data`` and return the payloads of all completed frames."""
        chunk = _as_bytes(data, "data")
        self._raise_if_failed()
        self._buffer += chunk
        frames: list[bytes] = []
        try:
            while True:
                frame = self._next_frame()
                if frame is None:
                    return frames
                frames.append(frame)
        except NetstringError as exc:
            self._error = exc
            raise

    def finish(self) -> None:
        """Raise :class:`NetstringError` if the stream ends mid-frame."""
        self._raise_if_failed()
        if not self.at_boundary:
            self._error = NetstringError(
                f"truncated netstring: {self.buffered} byte(s) of an incomplete frame"
            )
            raise self._error

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise NetstringError(f"decoder failed earlier: {self._error}")

    def _next_frame(self) -> bytes | None:
        if self._length is None:
            self._length = self._parse_length()
            if self._length is None:
                return None
        length = self._length
        if len(self._buffer) < length + 1:
            return None
        if self._buffer[length] != _COMMA:
            found = bytes(self._buffer[length : length + 1])
            raise NetstringError(f"expected ',' after {length}-byte payload, got {found!r}")
        payload = bytes(self._buffer[:length])
        del self._buffer[: length + 1]
        self._length = None
        return payload

    def _parse_length(self) -> int | None:
        """Consume the ``<len>:`` prefix, or return None if it is incomplete."""
        colon = self._buffer.find(_COLON)
        digits = self._buffer if colon < 0 else self._buffer[:colon]
        for byte in digits:
            if byte not in _DIGITS:
                raise NetstringError(f"invalid byte {bytes([byte])!r} in length prefix")
        if len(digits) > 1 and digits[0] == ord("0"):
            raise NetstringError("length prefix has a leading zero")
        if len(digits) > _MAX_PREFIX_DIGITS:
            raise NetstringError(f"length prefix longer than {_MAX_PREFIX_DIGITS} digits")
        if digits and self._max_length is not None:
            if int(digits) > self._max_length:
                raise NetstringError(
                    f"declared length exceeds max_length {self._max_length}"
                )
        if colon < 0:
            return None
        if colon == 0:
            raise NetstringError("empty length prefix")
        length = int(digits)
        del self._buffer[: colon + 1]
        return length


def decode_netstrings(data: BytesLike, max_length: int | None = None) -> list[bytes]:
    """Decode a complete stream of zero or more netstrings into payloads."""
    decoder = NetstringDecoder(max_length=max_length)
    frames = decoder.feed(data)
    decoder.finish()
    return frames


def decode_netstring(data: BytesLike, max_length: int | None = None) -> bytes:
    """Decode ``data`` that must hold exactly one netstring and nothing else."""
    frames = decode_netstrings(data, max_length=max_length)
    if len(frames) != 1:
        raise NetstringError(f"expected exactly one netstring, found {len(frames)}")
    return frames[0]
