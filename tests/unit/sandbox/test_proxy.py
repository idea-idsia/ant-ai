from __future__ import annotations

import asyncio

import pytest

from ant_ai.sandbox.integrations import _proxy
from ant_ai.sandbox.integrations._proxy import RefusedError, is_allowed, parse


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("pypi.org", True),
        ("a.example.com", True),
        ("a.b.example.com", True),
        ("example.com", False),
        ("badexample.com", False),
        ("evil-pypi.org", False),
        ("pypi.org.evil.com", False),
        ("www.pypi.org", False),
    ],
)
def test_is_allowed(host: str, allowed: bool):
    assert is_allowed(host, ["pypi.org", "*.example.com"]) is allowed


def test_parse_a_tunnel():
    head = b"CONNECT PyPI.org.:443 HTTP/1.1\r\nHost: other.com\r\n\r\n"
    assert parse(head) == ("pypi.org", 443, b"")


def test_parse_a_plain_request():
    head = (
        b"GET http://u@a.com:80/x?y=1 HTTP/1.1\r\nHost: other.com\r\nAccept: */*\r\n"
        b"Proxy-Connection: keep-alive\r\n\r\n"
    )
    assert parse(head) == (
        "a.com",
        80,
        b"GET /x?y=1 HTTP/1.1\r\nHost: a.com:80\r\nConnection: close\r\n"
        b"Accept: */*\r\n\r\n",
    )


@pytest.mark.parametrize(
    "line", [b"", b"GET / HTTP/1.1", b"GET ftp://a.com/ HTTP/1.1", b"CONNECT a:b c"]
)
def test_parse_refuses_the_rest(line: bytes):
    with pytest.raises(RefusedError):
        parse(line + b"\r\n\r\n")


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1"])
async def test_private_addresses_are_refused(host: str):
    with pytest.raises(RefusedError, match="no public address"):
        await _proxy.connect(host, 80)


async def _ask(request: bytes) -> bytes:
    """The answer of a proxy that allows `a.com`."""
    server = await asyncio.start_server(
        lambda r, w: _proxy.handle(r, w, ["a.com"]), "127.0.0.1", 0
    )
    async with server, asyncio.timeout(10):
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(request)
        writer.write_eof()
        answer = await reader.read()
        writer.close()
    return answer


@pytest.mark.parametrize(
    ("target", "reason"),
    [(b"b.com:443", b"b.com:443"), (b"a.com:22", b"a.com:22")],
)
async def test_other_hosts_and_ports_are_refused(target: bytes, reason: bytes):
    answer = await _ask(b"CONNECT " + target + b" HTTP/1.1\r\n\r\n")
    assert answer.startswith(b"HTTP/1.1 403 ")
    assert reason in answer


async def test_an_allowed_host_is_reached(monkeypatch):
    async def echo(reader, writer):
        writer.write(b"got " + await reader.read())
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)

    async def connect(host, port):
        assert (host, port) == ("a.com", 443)
        return await asyncio.open_connection(*upstream.sockets[0].getsockname())

    monkeypatch.setattr(_proxy, "connect", connect)
    async with upstream:
        answer = await _ask(b"CONNECT a.com:443 HTTP/1.1\r\n\r\nhello")
    assert answer == b"HTTP/1.1 200 Connection established\r\n\r\ngot hello"
