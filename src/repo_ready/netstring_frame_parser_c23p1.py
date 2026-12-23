"""DJB netstring framing: encoder and incremental streaming decoder.

A netstring is ``<length>:<payload>,`` where ``length`` is the canonical
decimal byte count of ``payload`` (no sign, no leading zeros).
"""

from __future__ import annotations

DEFAULT_MAX_LENGTH = 16 * 1024 * 1024


class NetstringError(ValueError):
    """Raised for malformed netstring input or invalid arguments."""


def _check_max_length(max_length: int) -> None:
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 0:
        raise NetstringError("max_length must be a non-negative integer")


def encode_netstring(payload: bytes, max_length: int = DEFAULT_MAX_LENGTH) -> bytes:
    """Encode ``payload`` as a single netstring."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise NetstringError("payload must be bytes-like")
    _check_max_length(max_length)
    data = bytes(payload)
    if len(data) > max_length:
        raise NetstringError("payload length exceeds max_length")
    return str(len(data)).encode("ascii") + b":" + data + b","


def encode_many(payloads: list[bytes]) -> bytes:
    """Encode several payloads and concatenate the frames."""
    return b"".join(encode_netstring(p) for p in payloads)


class NetstringDecoder:
    """Incremental decoder; feed arbitrary chunks, receive complete payloads.

    After any error the decoder is poisoned and re-raises on further use.
    """

    def __init__(self, max_length: int = DEFAULT_MAX_LENGTH) -> None:
        _check_max_length(max_length)
        self._max_length = max_length
        self._max_digits = len(str(max_length))
        self._buf = bytearray()
        self._expected: int | None = None  # payload length once header parsed
        self._error: NetstringError | None = None

    @property
    def pending(self) -> int:
        """Number of buffered bytes belonging to an incomplete frame."""
        return len(self._buf)

    def _fail(self, message: str) -> NetstringError:
        self._error = NetstringError(message)
        self._buf.clear()
        return self._error

    def feed(self, chunk: bytes) -> list[bytes]:
        """Consume ``chunk`` and return all newly completed payloads."""
        if self._error is not None:
            raise self._error
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise NetstringError("chunk must be bytes-like")
        self._buf.extend(chunk)
        out: list[bytes] = []
        while True:
            if self._expected is None:
                if not self._parse_header():
                    break
            n = self._expected
            assert n is not None
            if len(self._buf) < n + 1:
                break
            if self._buf[n] != 0x2C:
                raise self._fail("missing trailing comma")
            out.append(bytes(self._buf[:n]))
            del self._buf[: n + 1]
            self._expected = None
        return out

    def _parse_header(self) -> bool:
        buf = self._buf
        if not buf:
            return False
        i = 0
        while i < len(buf) and 0x30 <= buf[i] <= 0x39:
            i += 1
        if i == len(buf):
            # only digits so far; validate what we can
            if i > 1 and buf[0] == 0x30:
                raise self._fail("leading zero in length")
            if i > self._max_digits:
                raise self._fail("length exceeds max_length")
            return False
        if i == 0:
            raise self._fail("invalid length: expected digits")
        if buf[i] != 0x3A:
            raise self._fail("invalid length terminator: expected ':'")
        if i > 1 and buf[0] == 0x30:
            raise self._fail("leading zero in length")
        length = int(bytes(buf[:i]))
        if length > self._max_length:
            raise self._fail("length exceeds max_length")
        del buf[: i + 1]
        self._expected = length
        return True

    def finish(self) -> None:
        """Signal end of stream; raise if a frame is incomplete."""
        if self._error is not None:
            raise self._error
        if self._buf or self._expected is not None:
            raise self._fail("truncated netstring at end of stream")


def decode_stream(data: bytes, max_length: int = DEFAULT_MAX_LENGTH) -> list[bytes]:
    """Decode a complete buffer of concatenated netstrings."""
    decoder = NetstringDecoder(max_length)
    out = decoder.feed(data)
    decoder.finish()
    return out


def decode_netstring(data: bytes, max_length: int = DEFAULT_MAX_LENGTH) -> bytes:
    """Decode a buffer holding exactly one netstring."""
    frames = decode_stream(data, max_length)
    if len(frames) != 1:
        raise NetstringError("expected exactly one netstring")
    return frames[0]
