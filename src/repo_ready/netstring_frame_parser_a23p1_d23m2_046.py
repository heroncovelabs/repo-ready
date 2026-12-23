"""DJB netstring framing: encoder and incremental streaming decoder.

A netstring frames a byte payload as ``<len>:<payload>,`` where ``<len>`` is the
decimal byte length of the payload. Strict rules enforced here:

* the length header is non-empty, ASCII digits only;
* no leading zeros (``"0"`` is allowed, ``"01"`` is not);
* the payload is exactly ``<len>`` bytes;
* the byte after the payload must be a comma.

The decoder is incremental: bytes may arrive in arbitrary chunks and complete
frames are returned as soon as they are available. Any framing violation raises
:class:`NetstringError` and puts the decoder into a failed state that rejects
further input.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "NetstringError",
    "NetstringDecoder",
    "encode",
    "decode_all",
]

DEFAULT_MAX_LENGTH = 1_000_000

_DIGITS = frozenset(b"0123456789")
_COLON = ord(":")
_COMMA = ord(",")


class NetstringError(ValueError):
    """Raised for malformed input, invalid arguments or truncated streams."""


def encode(payload: bytes | str, encoding: str = "utf-8") -> bytes:
    """Encode ``payload`` as a netstring.

    ``str`` payloads are encoded with ``encoding`` (UTF-8 by default). The
    length prefix is the byte length of the encoded payload.

    >>> encode(b"hello")
    b'5:hello,'
    >>> encode("")
    b'0:,'
    """
    if isinstance(payload, str):
        if not isinstance(encoding, str) or not encoding:
            raise NetstringError("encoding must be a non-empty string")
        try:
            data = payload.encode(encoding)
        except (LookupError, UnicodeEncodeError) as exc:
            raise NetstringError(f"cannot encode payload: {exc}") from exc
    elif isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
    else:
        raise NetstringError(
            f"payload must be bytes or str, not {type(payload).__name__}"
        )
    return str(len(data)).encode("ascii") + b":" + data + b","


def decode_all(data: bytes, max_length: int = DEFAULT_MAX_LENGTH) -> list[bytes]:
    """Decode a complete netstring stream and return its payloads.

    Raises :class:`NetstringError` if the stream is malformed or ends in the
    middle of a frame.
    """
    decoder = NetstringDecoder(max_length=max_length)
    frames = decoder.feed(data)
    decoder.finish()
    return frames


class NetstringDecoder:
    """Incremental netstring decoder.

    Call :meth:`feed` with each chunk of received bytes; it returns the list of
    payloads completed by that chunk (possibly empty). Call :meth:`finish` once
    the stream is over to verify that no partial frame is left behind.

    ``max_length`` bounds the declared payload length so that a hostile header
    cannot make the decoder wait for an unbounded amount of data.
    """

    def __init__(self, max_length: int = DEFAULT_MAX_LENGTH) -> None:
        if isinstance(max_length, bool) or not isinstance(max_length, int):
            raise NetstringError("max_length must be an integer")
        if max_length < 0:
            raise NetstringError("max_length must be non-negative")
        self._max_length = max_length
        self._header_digits = len(str(max_length))
        self._buffer = bytearray()
        self._failed = False

    @property
    def max_length(self) -> int:
        """Largest payload length accepted by this decoder."""
        return self._max_length

    @property
    def pending_bytes(self) -> int:
        """Number of buffered bytes that do not yet form a complete frame."""
        return len(self._buffer)

    @property
    def failed(self) -> bool:
        """True once a framing error has been raised by this decoder."""
        return self._failed

    def feed(self, data: bytes | bytearray) -> list[bytes]:
        """Consume ``data`` and return every payload it completes, in order."""
        if not isinstance(data, (bytes, bytearray)):
            raise NetstringError(
                f"data must be bytes or bytearray, not {type(data).__name__}"
            )
        if self._failed:
            raise NetstringError("decoder is in a failed state after a framing error")
        self._buffer.extend(data)
        frames: list[bytes] = []
        while True:
            try:
                frame = self._parse_one()
            except NetstringError:
                self._failed = True
                raise
            if frame is None:
                break
            frames.append(frame)
        return frames

    def finish(self) -> None:
        """Declare end of stream; raise if a partial frame is still buffered."""
        if self._failed:
            raise NetstringError("decoder is in a failed state after a framing error")
        if self._buffer:
            raise NetstringError(
                f"truncated netstring: {len(self._buffer)} byte(s) of an incomplete frame"
            )

    def _parse_one(self) -> bytes | None:
        buf = self._buffer
        colon = buf.find(b":")
        if colon == -1:
            self._check_partial_header(buf)
            return None
        header = bytes(buf[:colon])
        length = self._parse_header(header)
        end = colon + 1 + length
        if len(buf) <= end:
            return None
        if buf[end] != _COMMA:
            raise NetstringError(
                f"expected ',' after {length}-byte payload, found byte {buf[end]:#04x}"
            )
        payload = bytes(buf[colon + 1 : end])
        del buf[: end + 1]
        return payload

    def _check_partial_header(self, buf: bytearray) -> None:
        if len(buf) > self._header_digits:
            raise NetstringError(
                f"length header longer than {self._header_digits} digits"
            )
        for byte in buf:
            if byte not in _DIGITS:
                raise NetstringError(
                    f"invalid byte {byte:#04x} in netstring length header"
                )
        if len(buf) >= 2 and buf[0] == ord("0"):
            raise NetstringError("leading zero in netstring length header")

    def _parse_header(self, header: bytes) -> int:
        if not header:
            raise NetstringError("empty netstring length header")
        if len(header) > self._header_digits:
            raise NetstringError(
                f"length header longer than {self._header_digits} digits"
            )
        for byte in header:
            if byte not in _DIGITS:
                raise NetstringError(
                    f"invalid byte {byte:#04x} in netstring length header"
                )
        if len(header) > 1 and header[0] == ord("0"):
            raise NetstringError("leading zero in netstring length header")
        length = int(header)
        if length > self._max_length:
            raise NetstringError(
                f"declared length {length} exceeds max_length {self._max_length}"
            )
        return length
