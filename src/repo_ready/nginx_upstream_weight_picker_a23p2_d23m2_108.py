"""Parse nginx-style weighted server lists and pick servers by smooth weighted round-robin."""

from __future__ import annotations

from dataclasses import dataclass


class UpstreamError(ValueError):
    """Raised for invalid server lists or picker arguments."""


@dataclass(frozen=True)
class Server:
    address: str
    weight: int = 1
    down: bool = False


def parse_servers(text: str) -> list[Server]:
    """Parse lines like ``server host:80 weight=3 down;``.

    Blank lines and ``#`` comments are skipped. Unknown options, bad weights
    and duplicate addresses raise UpstreamError.
    """
    if not isinstance(text, str):
        raise UpstreamError("server list must be a string")
    servers: list[Server] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.endswith(";"):
            line = line[:-1].rstrip()
        tokens = line.split()
        if tokens and tokens[0] == "server":
            tokens = tokens[1:]
        if not tokens:
            raise UpstreamError(f"line {lineno}: missing server address")
        address = tokens[0]
        if "=" in address or ";" in address or address == "down":
            raise UpstreamError(f"line {lineno}: invalid server address {address!r}")
        if address in seen:
            raise UpstreamError(f"line {lineno}: duplicate server {address!r}")
        weight: int | None = None
        down = False
        for tok in tokens[1:]:
            if tok == "down":
                if down:
                    raise UpstreamError(f"line {lineno}: duplicate option 'down'")
                down = True
            elif tok.startswith("weight="):
                if weight is not None:
                    raise UpstreamError(f"line {lineno}: duplicate option 'weight'")
                value = tok[len("weight="):]
                if not (value.isascii() and value.isdigit()) or int(value) < 1:
                    raise UpstreamError(f"line {lineno}: invalid weight {value!r}")
                weight = int(value)
            else:
                raise UpstreamError(f"line {lineno}: unknown option {tok!r}")
        seen.add(address)
        servers.append(Server(address, 1 if weight is None else weight, down))
    if not servers:
        raise UpstreamError("no servers defined")
    return servers


def pick_sequence(servers: list[Server], count: int) -> list[str]:
    """Return ``count`` addresses chosen by smooth weighted round-robin, skipping down servers."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise UpstreamError("count must be a non-negative integer")
    for s in servers:
        if isinstance(s.weight, bool) or not isinstance(s.weight, int) or s.weight < 1:
            raise UpstreamError(f"invalid weight for {s.address!r}")
    active = [s for s in servers if not s.down]
    if not active:
        raise UpstreamError("no servers available")
    total = sum(s.weight for s in active)
    current = [0] * len(active)
    result: list[str] = []
    for _ in range(count):
        for i, s in enumerate(active):
            current[i] += s.weight
        best = 0
        for i in range(1, len(active)):
            if current[i] > current[best]:
                best = i
        current[best] -= total
        result.append(active[best].address)
    return result
