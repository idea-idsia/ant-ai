"""A stdio MCP server that speaks only the 2026-07-28 protocol, without the SDK.

It refuses `initialize`, and adds its process id to the file named by its argument.
"""

import json
import os
import sys
from pathlib import Path

VERSION: str = "2026-07-28"
CACHE: dict = {"ttlMs": 0, "cacheScope": "private"}
RESULTS: dict[str, dict] = {
    "server/discover": {
        "supportedVersions": [VERSION],
        "capabilities": {"tools": {}},
        **CACHE,
    },
    "tools/list": {
        "tools": [{"name": "ping", "inputSchema": {"type": "object"}}],
        **CACHE,
    },
    "tools/call": {"content": [{"type": "text", "text": "pong"}]},
}

with Path(sys.argv[1]).open("a") as pids:
    pids.write(f"{os.getpid()}\n")

for line in sys.stdin:
    message: dict = json.loads(line)
    if "id" not in message:
        continue
    reply: dict = {"jsonrpc": "2.0", "id": message["id"]}
    if message["method"] in RESULTS:
        reply["result"] = {"resultType": "complete", **RESULTS[message["method"]]}
    else:
        reply["error"] = {
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {
                "supported": [VERSION],
                "requested": message["params"].get("protocolVersion", ""),
            },
        }
    print(json.dumps(reply), flush=True)
