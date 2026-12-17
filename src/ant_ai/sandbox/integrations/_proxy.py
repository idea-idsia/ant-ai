"""The proxy that lets a sandbox reach an allowlist of hosts, and nothing else.

    python _proxy.py SECONDS HOST...

It runs in a container of its own, from the text of this file, so it imports only
the standard library.
"""

import asyncio
import ipaddress
import socket
import sys
from contextlib import suppress
from urllib.parse import urlsplit

PORT = 3128
READY = "ready"
_WEB_PORTS = (80, 443)
_SETUP_SECONDS = 30.0
_CHUNK = 1 << 16
_DROPPED = (b"host", b"connection", b"proxy-connection", b"proxy-authorization")


class RefusedError(Exception):
    """A request the proxy does not serve, with the status to answer."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status


def is_allowed(host: str, allowed: list[str]) -> bool:
    """Whether `host` is in `allowed`, where `*.` stands for any subdomain."""
    return any(
        host.endswith(entry[1:]) if entry.startswith("*.") else host == entry
        for entry in allowed
    )


def parse(head: bytes) -> tuple[str, int, bytes]:
    """The host and port a request is for, and what to send there first."""
    try:
        line, *headers = head.removesuffix(b"\r\n\r\n").split(b"\r\n")
        method, target, version = line.decode("ascii").split(" ")
        tunnel = method == "CONNECT"
        url = urlsplit(f"//{target}" if tunnel else target)
        host, port = (url.hostname or "").rstrip("."), url.port
    except ValueError as exc:
        raise RefusedError("400 Bad Request", "Invalid request") from exc
    if not host or (not tunnel and url.scheme != "http"):
        raise RefusedError("400 Bad Request", "Not a request for a proxy")
    if tunnel:
        return host, port or 443, b""
    path = (url.path or "/") + (f"?{url.query}" if url.query else "")
    # One request per connection: the client may want another host in the next.
    kept = [h for h in headers if h.split(b":")[0].strip().lower() not in _DROPPED]
    first = [
        f"{method} {path} {version}".encode(),
        f"Host: {url.netloc.rpartition('@')[2]}".encode(),
        b"Connection: close",
        *kept,
    ]
    return host, port or 80, b"\r\n".join(first) + b"\r\n\r\n"


async def connect(
    host: str, port: int
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to `host`, unless its address is private, such as the Docker host's."""
    loop = asyncio.get_running_loop()
    try:
        found = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RefusedError("502 Bad Gateway", f"Cannot resolve {host}") from exc
    addresses = [str(entry[4][0]) for entry in found]
    public = [a for a in addresses if ipaddress.ip_address(a).is_global]
    if not public:
        raise RefusedError("403 Forbidden", f"{host} has no public address")
    for address in public:
        with suppress(OSError):
            return await asyncio.open_connection(address, port)
    raise RefusedError("502 Bad Gateway", f"Cannot connect to {host}")


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while data := await reader.read(_CHUNK):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _tunnel(
    *ways: tuple[asyncio.StreamReader, asyncio.StreamWriter],
) -> None:
    """Pass bytes on in each way, until all have ended or one breaks."""
    try:
        async with asyncio.TaskGroup() as group:
            for reader, writer in ways:
                group.create_task(_pump(reader, writer))
    except* OSError:
        pass


async def handle(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, allowed: list[str]
) -> None:
    """Serve one connection."""
    upstream: asyncio.StreamWriter | None = None
    try:
        async with asyncio.timeout(_SETUP_SECONDS):
            host, port, first = parse(await reader.readuntil(b"\r\n\r\n"))
            if port not in _WEB_PORTS or not is_allowed(host, allowed):
                raise RefusedError(
                    "403 Forbidden", f"The sandbox may not reach {host}:{port}"
                )
            answers, upstream = await connect(host, port)
        if first:
            upstream.write(first)
        else:
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await _tunnel((reader, upstream), (answers, writer))
    except RefusedError as exc:
        body = f"{exc}\n".encode()
        writer.write(
            f"HTTP/1.1 {exc.status}\r\nContent-Type: text/plain\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        with suppress(OSError):
            await writer.drain()
    except OSError, EOFError, asyncio.LimitOverrunError:
        pass
    finally:
        for stream in (writer, upstream):
            if stream is not None:
                stream.close()


async def main(seconds: float, allowed: list[str]) -> None:
    """Serve until the input ends, as it does when the host process dies, or `seconds`."""
    ended = asyncio.StreamReader()
    await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(ended), sys.stdin
    )
    server = await asyncio.start_server(
        lambda reader, writer: handle(reader, writer, allowed), "0.0.0.0", PORT
    )
    print(READY, flush=True)
    with suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            await ended.read()
    # Else its end would wait for the connections still open.
    server.abort_clients()
    server.close()


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]), sys.argv[2:]))
