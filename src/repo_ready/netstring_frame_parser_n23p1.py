"""DJB netstring framing: encoder and incremental streaming decoder.

A netstring frames a byte payload as ``<length>:<payload>,`` where
``<length>`` is the payload size in bytes written as ASCII decimal digits
(see https://cr.yp.to/proto/netstrings.txt).

Validation is strict:

* the length prefix must be non-empty, contain only ASCII digits and must not
  carry leading zeros (``"0"`` itself is allowed);
* the payload must be exactly ``<length>`` bytes and be followed by ``,``;
* an optional ``max_length`` bounds the payload size, and oversized frames are
  rejected as soon as their header is read, before buffering the payload.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

__all__ = [
    "NetstringError",
    "NetstringDecoder",
    "encode_netstring",
    "encode_netstrings",
    "decode_netstring",
    "decode_netstrings",
]

_COLON = ord(":")
_COMMA = ord(",")
_ZERO = ord("0")


class NetstringError(ValueError):
    """Raised when input cannot be encoded or is not a valid netstring stream."""


def _check_max_length(max_length: Optional[int]) -> None:
    if max_length is None:
        return
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int or None")
    if max_length < 0:
        raise ValueError("max_length must be non-negative")


def _check_bytes(value: object, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be bytes-like, got {type(value).__name__}")
    return bytes(value)


def encode_netstring(payload: bytes) -> bytes:
    """Return ``payload`` framed as a single netstring."""
    data = _check_bytes(payload, "payload")
    return str(len(data)).encode("ascii") + b":" + data + b","


def encode_netstrings(payloads: Iterable[bytes]) -> bytes:
    """Return the concatenation of each payload framed as a netstring."""
    return b"".join(encode_netstring(payload) for payload in payloads)


class NetstringDecoder:
    """Incremental decoder that accepts arbitrary chunks of a netstring stream.

    Call :meth:`feed` with each chunk as it arrives; it returns every payload
    completed by that chunk, in order. Call :meth:`close` at end of stream to
    verify no partial frame remains. After an error the decoder is poisoned and
    rejects further input, since the stream position is no longer trustworthy.
    """

    def __init__(self, max_length: Optional[int] = None) -> None:
        _check_max_length(max_length)
        self._max_length = max_length
        # Enough digits for max_length; otherwise a generous fixed bound that
        # still stops a peer from streaming an unbounded length prefix.
        self._max_digits = len(str(max_length)) if max_length is not None else 20
        self._buffer = bytearray()
        self._expected: Optional[int] = None
        self._failed = False

    @property
    def buffered(self) -> int:
        """Number of bytes received but not yet emitted as a payload."""
        return len(self._buffer)

    @property
    def at_boundary(self) -> bool:
        """True when no partial frame is pending."""
        return not self._buffer and self._expected is None

    def feed(self, data: bytes) -> List[bytes]:
        """Consume ``data`` and return the payloads it completed."""
        chunk = _check_bytes(data, "data")
        if self._failed:
            raise NetstringError("decoder is in a failed state")
        self._buffer.extend(chunk)
        try:
            return self._drain()
        except NetstringError:
            self._failed = True
            raise

    def close(self) -> None:
        """Signal end of stream; raise if a frame is incomplete."""
        if self._failed:
            raise NetstringError("decoder is in a failed state")
        if not self.at_boundary:
            self._failed = True
            raise NetstringError("stream ended with an incomplete netstring")

    def _drain(self) -> List[bytes]:
        frames: List[bytes] = []
        while True:
            if self._expected is None and not self._parse_header():
                return frames
            assert self._expected is not None
            needed = self._expected + 1  # payload plus trailing comma
            if len(self._buffer) < needed:
                return frames
            if self._buffer[self._expected] != _COMMA:
                raise NetstringError("netstring payload not followed by ','")
            frames.append(bytes(self._buffer[: self._expected]))
            del self._buffer[:needed]
            self._expected = None

    def _parse_header(self) -> bool:
        """Parse a length prefix from the buffer; return False if incomplete."""
        colon = self._buffer.find(b":", 0, self._max_digits + 1)
        digits = self._buffer if colon < 0 else self._buffer[:colon]
        for byte in digits[: self._max_digits + 1]:
            if not _ZERO <= byte <= _ZERO + 9:
                raise NetstringError(f"invalid byte {bytes([byte])!r} in netstring length")
        if len(digits) > 1 and digits[0] == _ZERO:
            raise NetstringError("netstring length has a leading zero")
        if colon < 0:
            if len(self._buffer) > self._max_digits:
                raise NetstringError("netstring length prefix is too long")
            return False
        if colon == 0:
            raise NetstringError("netstring length is empty")
        length = int(digits)
        if self._max_length is not None and length > self._max_length:
            raise NetstringError(
                f"netstring length {length} exceeds max_length {self._max_length}"
            )
        del self._buffer[: colon + 1]
        self._expected = length
        return True


def decode_netstrings(data: bytes, max_length: Optional[int] = None) -> List[bytes]:
    """Decode a complete stream of zero or more netstrings."""
    decoder = NetstringDecoder(max_length=max_length)
    frames = decoder.feed(data)
    decoder.close()
    return frames


def decode_netstring(data: bytes, max_length: Optional[int] = None) -> bytes:
    """Decode ``data`` that must contain exactly one netstring."""
    frames = decode_netstrings(data, max_length=max_length)
    if len(frames) != 1:
        raise NetstringError(f"expected exactly one netstring, found {len(frames)}")
    return frames[0]
